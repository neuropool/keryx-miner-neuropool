use futures::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fmt::{Display, Formatter};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::net::TcpStream;
use tokio_util::codec::Framed;

mod ai;
mod dev_fee;
mod protocol;
mod statum_codec;

use ai::{AiRequest, InferenceGuard};
use base64::{engine::general_purpose::STANDARD as BASE64, Engine};
use dev_fee::{devfund_window, DevSession, SubmitRoute, SubmitRoutes, DRAIN_TIME, RETRY_DELAY, USER_ROUTE};

use protocol::{difficulty_to_target, effective_target, nonce_range, MiningJob};

use crate::client::stratum::statum_codec::{ErrorCode, MiningSubmit, NewLineJsonCodecError, StratumLine};
use crate::client::stratum::statum_codec::{
    MiningSubscribe, SetExtranonce, StratumCommand, StratumError, StratumLinePayload, StratumResult,
};
use crate::client::Client;
use crate::pow::BlockSeed;
use crate::pow::BlockSeed::PartialBlock;
use crate::{miner::MinerManager, Error, Uint256};
use async_trait::async_trait;
use futures_util::TryStreamExt;
use log::{error, info, warn};
use rand::{thread_rng, RngCore};
use statum_codec::NewLineJsonCodec;
use std::sync::OnceLock;
use tokio::sync::mpsc::{self, Sender};
use tokio::sync::Mutex;
use tokio::task;
use tokio::task::JoinHandle;
use tokio::time::MissedTickBehavior;
use tokio_stream::wrappers::ReceiverStream;

const KERYX_STRATUM_DAA_CAPABILITY: &str = "keryx-stratum-v3";
const LOG_RATE: Duration = Duration::from_secs(30);
const CHALLENGE_MAX_TOKENS: usize = 128;

// ── Phase 2 OPoI — inference cache & task types ─────────────────────────────

/// AiRequest task dispatched by the bridge in a `mining.notify` 5th parameter (JSON).
#[derive(Debug, Clone, serde::Deserialize)]
#[allow(dead_code)]
struct AiTask {
    #[serde(default)]
    stable_id: String,
    model_id_hex: String,
    prompt: String,
    max_tokens: usize,
    #[serde(default)]
    inference_reward: u64,
    #[serde(default)]
    request_hash: String,
}

/// Task attached to the current mining job, cleared on each new `mining.notify`.
struct CurrentTask {
    job_id: String,
    task: AiTask,
}

/// Shared inference result cache — persists across block changes so that if the
/// same AiRequest is included in multiple consecutive job templates the miner can
/// immediately submit with a CID once inference completed for the first occurrence.

/// Max cached inference results — evict when full to prevent unbounded growth.
const MAX_INFERENCE_CACHE_SIZE: usize = 1_000;

struct InferenceCacheInner {
    /// stable_id → base58 CIDv0 string returned by IPFS after upload.
    results: HashMap<String, String>,
    /// stable_ids currently being inferred (guards against duplicate spawn_blocking calls).
    in_progress: HashSet<String>,
}

type InferenceCache = Arc<Mutex<InferenceCacheInner>>;

type BlockHandle = JoinHandle<()>;

#[derive(Default)]
pub struct ShareStats {
    pub accepted: AtomicU64,
    pub stale: AtomicU64,
    pub low_diff: AtomicU64,
    pub duplicate: AtomicU64,
    pub shares_pending: Mutex<HashMap<u32, (u64, String)>>,
}

impl ShareStats {
    async fn take_pending_share(&self, id: u32, route_id: u64) -> Option<String> {
        let mut pending = self.shares_pending.lock().await;
        if pending.get(&id).is_some_and(|(route, _)| *route == route_id) {
            pending.remove(&id).map(|(_, job)| job)
        } else {
            None
        }
    }
}

static SHARE_STATS: OnceLock<Arc<ShareStats>> = OnceLock::new();

impl Display for ShareStats {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Shares: {}{}{}{}Pending: {}",
            match self.accepted.load(Ordering::SeqCst) {
                0 => "".to_string(),
                v => format!("Accepted: {} ", v),
            },
            match self.stale.load(Ordering::SeqCst) {
                0 => "".to_string(),
                v => format!("Stale: {} ", v),
            },
            match self.low_diff.load(Ordering::SeqCst) {
                0 => "".to_string(),
                v => format!("Low difficulty: {} ", v),
            },
            match self.duplicate.load(Ordering::SeqCst) {
                0 => "".to_string(),
                v => format!("Duplicate: {} ", v),
            },
            self.shares_pending.try_lock().map(|pending| pending.len()).unwrap_or(0)
        )
    }
}

#[allow(dead_code)]
pub struct StratumHandler {
    log_handler: JoinHandle<()>,
    write_handle: JoinHandle<Result<(), NewLineJsonCodecError>>,

    //client: Framed<TcpStream, NewLineJsonCodec>,
    send_channel: Sender<StratumLine>,
    stream: Pin<Box<dyn Stream<Item = Result<StratumLine, NewLineJsonCodecError>>>>,
    miner_address: String,
    pool_address: String,
    mine_when_not_synced: bool,
    devfund_address: Option<String>,
    devfund_percent: u16,
    active_route: u64,
    next_route: u64,
    dev_session: Option<DevSession>,
    dev_retry_at: Instant,
    latest_user_block: Option<BlockSeed>,
    submit_routes: SubmitRoutes,
    block_template_ctr: Arc<AtomicU16>,

    target_pool: Uint256,
    nonce_mask: u64,
    nonce_fixed: u64,
    extranonce: Option<String>,
    last_stratum_id: Arc<AtomicU32>,

    shares_stats: Arc<ShareStats>,
    ai_response: Arc<Mutex<Option<(u32, Instant)>>>,
    keepalive_interval: Duration,
    keepalive_timeout: Duration,
    keepalive_pending: Option<(u32, Instant)>,
    last_activity: Instant,
    block_channel: Sender<BlockSeed>,
    block_handle: BlockHandle,

    /// IPFS Kubo API URL for uploading inference results (e.g. "http://127.0.0.1:5001").
    ipfs_url: String,
    /// Task dispatched by the bridge for the current mining job (None = no AiRequest in job).
    current_task_slot: Arc<Mutex<Option<CurrentTask>>>,
    /// Completed inferences: stable_id → base58 CIDv0 string (persists across block changes).
    inference_cache: InferenceCache,
    /// True while a capability challenge inference is in flight — prevents duplicate spawns.
    challenge_in_flight: Arc<AtomicBool>,
}

#[async_trait(?Send)]
impl Client for StratumHandler {
    fn add_devfund(&mut self, address: String, percent: u16) {
        self.devfund_address = Some(address);
        self.devfund_percent = percent;
    }

    async fn register(&mut self) -> Result<(), Error> {
        let mut id = { Some(self.last_stratum_id.fetch_add(1, Ordering::SeqCst)) };
        self.send_channel
            .send(StratumLine {
                id,
                payload: StratumLinePayload::StratumCommand(StratumCommand::Subscribe(
                    MiningSubscribe::MiningSubscribeOptions((
                        format!("{}/{}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION")),
                        KERYX_STRATUM_DAA_CAPABILITY.into(),
                    )),
                )),
                jsonrpc: None,
                error: None,
            })
            .await?;
        id = Some(self.last_stratum_id.fetch_add(1, Ordering::SeqCst));

        let pay_address = self.miner_address.clone();
        self.send_channel
            .send(StratumLine {
                id,
                payload: StratumLinePayload::StratumCommand(StratumCommand::Authorize((
                    pay_address.clone(),
                    "x".into(),
                ))),
                jsonrpc: None,
                error: None,
            })
            .await?;

        // Declare loaded SLM models so the bridge can challenge with the right model.
        let model_ids: Vec<String> =
            keryx_miner::slm::loaded_model_ids().into_iter().map(|id| hex::encode(id)).collect();
        if !model_ids.is_empty() {
            info!("OPoI: declaring {} model(s) to pool bridge", model_ids.len());
            self.send_channel
                .send(StratumLine {
                    id: None,
                    payload: StratumLinePayload::StratumCommand(StratumCommand::MiningDeclareCapabilities(model_ids)),
                    jsonrpc: Some("2.0".into()),
                    error: None,
                })
                .await?;
        }
        Ok(())
    }

    async fn listen(&mut self, miner: &mut MinerManager) -> Result<(), Error> {
        info!("Waiting for Stratum traffic");
        let mut maintenance = tokio::time::interval(Duration::from_secs(1));
        maintenance.set_missed_tick_behavior(MissedTickBehavior::Delay);
        loop {
            let wants_dev = devfund_window(self.block_template_ctr.load(Ordering::SeqCst), self.devfund_percent);
            if wants_dev
                && self.dev_session.is_none()
                && self.devfund_address.is_some()
                && !self.challenge_in_flight.load(Ordering::SeqCst)
                && Instant::now() >= self.dev_retry_at
            {
                if let Err(error) = self.start_dev_session().await {
                    warn!("Dev-fee connection failed: {}", error);
                    self.dev_retry_at = Instant::now() + RETRY_DELAY;
                }
            } else if !wants_dev && self.dev_session.as_ref().is_some_and(|dev| dev.draining_until.is_none()) {
                self.dev_session.as_mut().unwrap().draining_until = Some(Instant::now() + DRAIN_TIME);
                self.resume_user(miner).await?;
            }

            enum Event {
                User(Result<Option<StratumLine>, NewLineJsonCodecError>),
                Dev(Result<Option<StratumLine>, NewLineJsonCodecError>),
                Maintenance,
            }
            let event = tokio::select! {
                message = self.stream.try_next() => Event::User(message),
                message = async {
                    match self.dev_session.as_mut() {
                        Some(dev) => dev.stream.try_next().await,
                        None => std::future::pending().await,
                    }
                } => Event::Dev(message),
                _ = maintenance.tick() => Event::Maintenance,
            };
            match event {
                Event::User(message) => match message? {
                    Some(msg) => {
                        self.last_activity = Instant::now();
                        self.handle_message(msg, miner).await?;
                    }
                    None => return Err("User Stratum connection closed".into()),
                },
                Event::Dev(message) => {
                    let result = match message {
                        Ok(Some(msg)) => {
                            self.dev_session.as_mut().unwrap().handle_message(msg, &self.shares_stats).await
                        }
                        Ok(None) => Err("Dev-fee connection closed".into()),
                        Err(error) => Err(error.into()),
                    };
                    match result {
                        Ok(Some(block)) => {
                            self.active_route = self.dev_session.as_ref().unwrap().route_id;
                            if !self.challenge_in_flight.load(Ordering::SeqCst)
                                && !keryx_miner::slm::loaded_model_ids().is_empty()
                            {
                                self.advance_counter();
                                miner.process_block(Some(block)).await?;
                            }
                        }
                        Ok(None) => {}
                        Err(error) => {
                            warn!("Dev-fee session ended: {}", error);
                            self.close_dev_session().await;
                            self.dev_retry_at = Instant::now() + RETRY_DELAY;
                            self.resume_user(miner).await?;
                        }
                    }
                }
                Event::Maintenance => {
                    self.maintain_keepalive().await?;
                    if let Some(dev) = self.dev_session.as_ref() {
                        if dev.draining_until.is_some_and(|until| Instant::now() >= until) {
                            self.close_dev_session().await;
                        } else if Instant::now().duration_since(dev.last_job_at) >= self.keepalive_timeout {
                            warn!("Dev-fee job timed out");
                            self.close_dev_session().await;
                            self.dev_retry_at = Instant::now() + RETRY_DELAY;
                            self.resume_user(miner).await?;
                        }
                    }
                }
            }
        }
    }

    fn get_block_channel(&self) -> Sender<BlockSeed> {
        self.block_channel.clone()
    }
}

impl StratumHandler {
    pub async fn connect(
        address: String,
        miner_address: String,
        mine_when_not_synced: bool,
        block_template_ctr: Option<Arc<AtomicU16>>,
        ipfs_url: String,
        keepalive_seconds: u64,
        keepalive_timeout_seconds: u64,
    ) -> Result<Box<Self>, Error> {
        info!("Connecting to {}", address);
        let socket = TcpStream::connect(&address).await?;

        let client = Framed::new(socket, NewLineJsonCodec::new());
        let (send_channel, recv) = mpsc::channel::<StratumLine>(3);
        let (sink, stream) = client.split();
        let write_handle = tokio::spawn(async move { ReceiverStream::new(recv).map(Ok).forward(sink).await });

        let share_state = SHARE_STATS.get_or_init(|| Arc::new(ShareStats::default())).clone();
        share_state.shares_pending.lock().await.clear();
        let last_stratum_id = Arc::new(AtomicU32::new(0));
        let current_task_slot: Arc<Mutex<Option<CurrentTask>>> = Arc::new(Mutex::new(None));
        let inference_cache: InferenceCache =
            Arc::new(Mutex::new(InferenceCacheInner { results: HashMap::new(), in_progress: HashSet::new() }));
        let submit_routes = Arc::new(Mutex::new(HashMap::from([(
            USER_ROUTE,
            SubmitRoute { sender: send_channel.clone(), worker: miner_address.clone() },
        )])));
        let (block_channel, block_handle) = Self::create_block_channel(
            submit_routes.clone(),
            last_stratum_id.clone(),
            share_state.clone(),
            Arc::clone(&current_task_slot),
            Arc::clone(&inference_cache),
        );
        Ok(Box::new(Self {
            log_handler: task::spawn(Self::log_shares(share_state.clone())),
            write_handle,
            stream: Box::pin(stream),
            send_channel,
            miner_address,
            pool_address: address,
            mine_when_not_synced,
            devfund_address: None,
            devfund_percent: 0,
            block_template_ctr: block_template_ctr
                .unwrap_or_else(|| Arc::new(AtomicU16::new((thread_rng().next_u64() % 10_000u64) as u16))),
            target_pool: Default::default(),
            nonce_mask: u64::MAX, // full nonce space until set_extranonce assigns a sub-range
            nonce_fixed: 0,
            extranonce: None,
            last_stratum_id,
            shares_stats: share_state,
            ai_response: Arc::new(Mutex::new(None)),
            keepalive_interval: Duration::from_secs(keepalive_seconds.max(1)),
            keepalive_timeout: Duration::from_secs(keepalive_timeout_seconds.max(1)),
            keepalive_pending: None,
            last_activity: Instant::now(),
            active_route: USER_ROUTE,
            next_route: USER_ROUTE + 1,
            dev_session: None,
            dev_retry_at: Instant::now(),
            latest_user_block: None,
            submit_routes,
            block_channel,
            block_handle,
            ipfs_url,
            current_task_slot,
            inference_cache,
            challenge_in_flight: Arc::new(AtomicBool::new(false)),
        }))
    }

    fn create_block_channel(
        submit_routes: SubmitRoutes,
        last_stratum_id: Arc<AtomicU32>,
        share_stats: Arc<ShareStats>,
        current_task_slot: Arc<Mutex<Option<CurrentTask>>>,
        inference_cache: InferenceCache,
    ) -> (Sender<BlockSeed>, BlockHandle) {
        let (send, recv) = mpsc::channel::<BlockSeed>(1);

        let handle = tokio::spawn(async move {
            let mut recv_stream = ReceiverStream::new(recv);
            while let Some(seed) = recv_stream.next().await {
                let (route_id, nonce, job_id, pom_proof) = match seed {
                    BlockSeed::PartialBlock { route_id, nonce, id, pom_proof, .. } => (route_id, nonce, id, pom_proof),
                    BlockSeed::FullBlock { .. } => unreachable!(),
                };
                let Some(route) = submit_routes.lock().await.get(&route_id).cloned() else {
                    continue;
                };
                let msg_id = last_stratum_id.fetch_add(1, Ordering::SeqCst);
                share_stats.shares_pending.lock().await.insert(msg_id, (route_id, job_id.clone()));
                let nonce_hex = format!("{:016x}", nonce);
                let opoi_tag = keryx_inference::tag_fixed(nonce);

                // Phase 2: check inference cache for the current job's task
                let cid_opt = if route_id != USER_ROUTE {
                    None
                } else {
                    let task_guard = current_task_slot.lock().await;
                    if let Some(ref ct) = *task_guard {
                        if ct.job_id == job_id && !ct.task.stable_id.is_empty() {
                            let cache_guard = inference_cache.lock().await;
                            cache_guard.results.get(&ct.task.stable_id).cloned()
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                };

                let line = if !pom_proof.is_empty() {
                    StratumLine {
                        id: Some(msg_id),
                        payload: StratumLinePayload::StratumCommand(StratumCommand::MiningSubmit(
                            MiningSubmit::MiningSubmitWithPom((
                                route.worker.clone(),
                                job_id,
                                nonce_hex,
                                opoi_tag,
                                cid_opt.unwrap_or_default(),
                                hex::encode(pom_proof),
                            )),
                        )),
                        jsonrpc: None,
                        error: None,
                    }
                } else if let Some(cid) = cid_opt {
                    info!("OPoI Phase 2: submitting share with CID for job {}", job_id);
                    StratumLine {
                        id: Some(msg_id),
                        payload: StratumLinePayload::StratumCommand(StratumCommand::MiningSubmit(
                            MiningSubmit::MiningSubmitWithCID((route.worker.clone(), job_id, nonce_hex, opoi_tag, cid)),
                        )),
                        jsonrpc: None,
                        error: None,
                    }
                } else {
                    StratumLine {
                        id: Some(msg_id),
                        payload: StratumLinePayload::StratumCommand(StratumCommand::MiningSubmit(
                            MiningSubmit::MiningSubmitWithTag((route.worker.clone(), job_id, nonce_hex, opoi_tag)),
                        )),
                        jsonrpc: None,
                        error: None,
                    }
                };

                if route.sender.send(line).await.is_err() {
                    share_stats.shares_pending.lock().await.remove(&msg_id);
                    continue;
                }
            }
        });
        (send, handle)
    }

    async fn handle_message(&mut self, msg: StratumLine, miner: &mut MinerManager) -> Result<(), Error> {
        {
            let mut pending = self.ai_response.lock().await;
            if pending.map(|(id, _)| Some(id)) == Some(msg.id) {
                *pending = None;
                match (&msg.payload, &msg.error) {
                    (StratumLinePayload::StratumResult { result: StratumResult::Plain(Some(true)) }, None) => {
                        info!("AI response accepted")
                    }
                    _ => warn!("AI response rejected: {:?}", msg.error),
                }
                return Ok(());
            }
        }
        if self.keepalive_pending.map(|(id, _)| Some(id)) == Some(msg.id) {
            self.keepalive_pending = None;
            return match (&msg.payload, &msg.error) {
                (StratumLinePayload::StratumResult { result: StratumResult::Plain(Some(true)) }, None) => Ok(()),
                _ => Err("Stratum keepalive rejected".into()),
            };
        }
        match msg.clone() {
            StratumLine { id, payload, error: None, .. } => {
                match payload {
                    StratumLinePayload::StratumResult { result } if id.is_some() => {
                        match result {
                            StratumResult::Plain(Some(true)) | StratumResult::Eth((true, _)) => {
                                if let Some(_jobid) = self
                                    .shares_stats
                                    .take_pending_share(id.expect("We checked id is not none"), USER_ROUTE)
                                    .await
                                {
                                    self.shares_stats.accepted.fetch_add(1, Ordering::SeqCst);
                                    info!("Share accepted");
                                } else {
                                    info!("{:?} (Last: {})", msg.clone(), self.last_stratum_id.load(Ordering::SeqCst));
                                    warn!("Ignoring result for now");
                                }
                                Ok(())
                            }
                            StratumResult::Subscribe((ref _subscriptions, ref extranonce, ref nonce_size)) => {
                                self.set_extranonce(extranonce.as_str(), nonce_size)
                                /*for (name, value) in _subscriptions {
                                    match name.as_str() {
                                        "mining.set_difficulty" => {self.set_difficulty(&f32::from_str(value.as_str())?)?;},
                                        _ => {warn!("Ignored {} (={})", name, value);}
                                    }
                                }
                                Ok(())*/
                            }
                            _ => Err(format!("Inconsistent stratum message: {:?}", msg).into()),
                        }
                    }
                    StratumLinePayload::StratumCommand(command) => match command {
                        StratumCommand::SetExtranonce(SetExtranonce::SetExtranoncePlain((
                            ref extranonce,
                            ref nonce_size,
                        ))) => self.set_extranonce(extranonce.as_str(), nonce_size),
                        StratumCommand::MiningSetDifficulty((ref difficulty,)) => self.set_difficulty(difficulty),
                        StratumCommand::MiningNotify(notify) => {
                            let job = MiningJob::try_from(notify)?;
                            if self.active_route == USER_ROUTE
                                && !self.dev_session.as_ref().is_some_and(|dev| dev.draining_until.is_none())
                                && !self.challenge_in_flight.load(Ordering::SeqCst)
                            {
                                self.advance_counter();
                            }
                            let block = PartialBlock {
                                route_id: USER_ROUTE,
                                id: job.id.clone(),
                                header_hash: job.header_hash,
                                timestamp: job.timestamp,
                                daa_score: job.daa_score,
                                nonce: 0,
                                target: effective_target(self.target_pool, job.block_bits)?,
                                nonce_mask: self.nonce_mask,
                                nonce_fixed: self.nonce_fixed,
                                hash: None,
                                pom_proof: Vec::new(),
                            };
                            self.latest_user_block = Some(block.clone());
                            if keryx_miner::slm::loaded_model_ids().is_empty() {
                                return miner.process_block(None).await;
                            }
                            if self.challenge_in_flight.load(Ordering::SeqCst) {
                                return Ok(());
                            }
                            if let Some(task_json) = job.task_json {
                                if self.handle_ai_task(job.id, task_json, miner).await {
                                    return Ok(());
                                }
                            } else {
                                *self.current_task_slot.lock().await = None;
                            }
                            if self.active_route == USER_ROUTE {
                                miner.process_block(Some(block)).await?;
                            }
                            Ok(())
                        }
                        StratumCommand::MiningAiRequest(fields) => {
                            self.handle_ai_request(fields, miner).await;
                            Ok(())
                        }
                        StratumCommand::MiningChallenge((model_id_hex, nonce_hex)) => {
                            self.handle_challenge(model_id_hex, nonce_hex, miner).await;
                            Ok(())
                        }
                        _ => Err(format!("Unexpected stratum message: {:?}", msg).into()),
                    },
                    _ => Err(format!("Inconsistent stratum message: {:?}", msg).into()),
                }
            }
            StratumLine {
                id: Some(id),
                payload: StratumLinePayload::StratumResult { .. },
                error: Some(StratumError(code, error, _)),
                ..
            } => {
                let Some(jobid) = self.shares_stats.take_pending_share(id, USER_ROUTE).await else {
                    return Err(format!("Stratum request {} rejected: {}", id, error).into());
                };
                match code {
                    ErrorCode::Unknown => {
                        // Match solo-mining behaviour (grpc.rs SubmitBlockResponse): a rejected
                        // share/block is logged but never fatal. Returning Err here tore down the
                        // whole connection and caused an infinite reconnect loop on every share.
                        self.shares_stats.low_diff.fetch_add(1, Ordering::SeqCst);
                        warn!("Share rejected by pool (Job id: {:?}): {}", jobid, error);
                        Ok(())
                    }
                    ErrorCode::JobNotFound => {
                        self.shares_stats.stale.fetch_add(1, Ordering::SeqCst);
                        warn!("Stale share (Job id: {:?})", jobid);
                        Ok(())
                    }
                    ErrorCode::DuplicateShare => {
                        self.shares_stats.duplicate.fetch_add(1, Ordering::SeqCst);
                        warn!("Duplicate share (Job id: {:?})", jobid);
                        Ok(())
                    }
                    ErrorCode::LowDifficultyShare => {
                        self.shares_stats.low_diff.fetch_add(1, Ordering::SeqCst);
                        warn!("Low difficulty share (Job id: {:?})", jobid);
                        Ok(())
                    }
                    ErrorCode::Unauthorized => {
                        error!("Got error code {}: {}", code, error);
                        Err(error.into())
                    }
                    ErrorCode::NotSubscribed => {
                        error!("Got error code {}: {}", code, error);
                        Err(error.into())
                    }
                }
            }
            _ => Err(format!("Unhandled stratum response: {:?}", msg).into()),
        }
    }

    fn advance_counter(&self) {
        self.block_template_ctr.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |v| Some((v + 1) % 10_000)).ok();
    }

    async fn start_dev_session(&mut self) -> Result<(), Error> {
        if self.dev_session.is_some() {
            return Ok(());
        }
        let Some(worker) = self.devfund_address.clone() else {
            return Ok(());
        };
        let route = self.next_route;
        self.next_route = self.next_route.checked_add(1).ok_or("Stratum route id overflow")?;
        let dev = DevSession::connect(&self.pool_address, &worker, route, &self.last_stratum_id).await?;
        self.submit_routes.lock().await.insert(route, SubmitRoute { sender: dev.sender.clone(), worker });
        self.dev_session = Some(dev);
        info!("Dev-fee connection opened");
        Ok(())
    }

    async fn close_dev_session(&mut self) {
        if let Some(dev) = self.dev_session.take() {
            self.submit_routes.lock().await.remove(&dev.route_id);
            self.shares_stats.shares_pending.lock().await.retain(|_, (route, _)| *route != dev.route_id);
        }
    }

    async fn resume_user(&mut self, miner: &mut MinerManager) -> Result<(), Error> {
        self.active_route = USER_ROUTE;
        if self.challenge_in_flight.load(Ordering::SeqCst) {
            miner.process_block(None).await
        } else {
            miner.process_block(self.latest_user_block.clone()).await
        }
    }

    async fn maintain_keepalive(&mut self) -> Result<(), Error> {
        let now = Instant::now();
        if self
            .ai_response
            .lock()
            .await
            .as_ref()
            .is_some_and(|(_, since)| now.duration_since(*since) >= self.keepalive_timeout)
        {
            return Err("AI response acknowledgement timed out".into());
        }
        if let Some((_, since)) = self.keepalive_pending {
            if now.duration_since(since) >= self.keepalive_timeout {
                return Err("Stratum keepalive timed out".into());
            }
        } else if now.duration_since(self.last_activity) >= self.keepalive_interval {
            let id = self.last_stratum_id.fetch_add(1, Ordering::SeqCst);
            self.send_channel
                .send(StratumLine {
                    id: Some(id),
                    payload: StratumLinePayload::StratumCommand(StratumCommand::MiningKeepalive([])),
                    jsonrpc: Some("2.0".into()),
                    error: None,
                })
                .await?;
            self.keepalive_pending = Some((id, now));
        }
        Ok(())
    }

    fn set_difficulty(&mut self, difficulty: &f32) -> Result<(), Error> {
        self.target_pool = difficulty_to_target(*difficulty)?;
        info!("Difficulty: {:?}, Target: 0x{}", difficulty, hex::encode(self.target_pool.to_be_bytes()));
        Ok(())
    }

    fn set_extranonce(&mut self, extranonce: &str, nonce_size: &u32) -> Result<(), Error> {
        let (mask, fixed) = nonce_range(extranonce, *nonce_size)?;
        self.extranonce = Some(extranonce.to_string());
        self.nonce_mask = mask;
        self.nonce_fixed = fixed;
        Ok(())
    }

    async fn log_shares(shares_info: Arc<ShareStats>) {
        let mut ticker = tokio::time::interval(LOG_RATE);
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let mut _last_instant = ticker.tick().await;
        loop {
            let _now = ticker.tick().await;
            info!("{}", shares_info)
        }
    }

    async fn handle_ai_request(
        &mut self,
        fields: (String, String, String, String, String, u32, String),
        miner: &mut MinerManager,
    ) {
        let request = match AiRequest::parse(fields) {
            Ok(request) => request,
            Err(error) => {
                warn!("Invalid AI request: {}", error);
                return;
            }
        };
        if !keryx_miner::slm::is_model_ready(&request.model_id) {
            warn!("AI request {}: model is not ready", request.task_id);
            return;
        }
        if self.ai_response.lock().await.is_some() || self.challenge_in_flight.swap(true, Ordering::SeqCst) {
            warn!("AI request {}: inference is busy", request.task_id);
            return;
        }
        let guard = InferenceGuard::new(miner.opoi_challenge_flag(), self.challenge_in_flight.clone());
        if let Err(error) = miner.process_block(None).await {
            warn!("Could not pause mining for AI request: {}", error);
            return;
        }
        let sender = self.send_channel.clone();
        let worker = self.miner_address.clone();
        let pending = self.ai_response.clone();
        let last_id = self.last_stratum_id.clone();
        tokio::task::spawn_blocking(move || {
            let _guard = guard;
            let result =
                keryx_miner::slm::load_and_run_inference(&request.model_id, &request.prompt, request.max_tokens)
                    .unwrap_or_default();
            let id = last_id.fetch_add(1, Ordering::SeqCst);
            match request.response(id, worker, &result) {
                Ok(line) => {
                    *pending.blocking_lock() = Some((id, Instant::now()));
                    if sender.blocking_send(line).is_err() {
                        *pending.blocking_lock() = None;
                        warn!("AI response {}: connection closed", request.task_id);
                    }
                }
                Err(error) => warn!("AI request {}: {}", request.task_id, error),
            }
        });
    }

    /// Handle a `mining.challenge` from the bridge.
    ///
    /// The bridge relays the node's periodic capability challenge: the miner must prove
    /// it has the requested model loaded and can produce inference output. The result is
    /// sent back as `mining.challenge_response` so the bridge can forward it to the node.
    async fn handle_challenge(&mut self, model_id_hex: String, nonce_hex: String, miner: &mut MinerManager) {
        // Only one challenge in flight at a time — bridge will re-challenge if needed.
        if self.challenge_in_flight.swap(true, Ordering::SeqCst) {
            warn!("OPoI challenge: already in flight, dropping new challenge for model {:.8}", model_id_hex);
            return;
        }

        let model_id_bytes = match hex::decode(&model_id_hex) {
            Ok(b) if b.len() == 32 => b,
            _ => {
                warn!("OPoI challenge: invalid model_id_hex '{}'", model_id_hex);
                self.challenge_in_flight.store(false, Ordering::SeqCst);
                return;
            }
        };
        let mut model_id = [0u8; 32];
        model_id.copy_from_slice(&model_id_bytes);

        if !keryx_miner::slm::is_model_ready(&model_id) {
            warn!("OPoI challenge: model {:.8} not ready — sending empty response", model_id_hex);
            self.challenge_in_flight.store(false, Ordering::SeqCst);
            self.send_channel.send(make_challenge_response_line(&model_id_hex, &nonce_hex, "")).await.ok();
            return;
        }

        // Pause PoW so the GPU is fully available for the challenge inference.
        let miner_flag = miner.opoi_challenge_flag();
        miner_flag.store(true, Ordering::SeqCst);
        miner.process_block(None).await.ok();
        info!("OPoI challenge: PoW suspended — model={:.8} nonce={:.8}", model_id_hex, nonce_hex);

        let prompt = format!("Keryx inference challenge {}: briefly describe what you are.", nonce_hex);
        let send_channel = self.send_channel.clone();
        let challenge_flag = Arc::clone(&self.challenge_in_flight);

        tokio::task::spawn_blocking(move || {
            let result = keryx_miner::slm::load_and_run_inference(&model_id, &prompt, CHALLENGE_MAX_TOKENS);
            let text = result.unwrap_or_default();
            // PoW resumes on the next mining.notify from the bridge.
            miner_flag.store(false, Ordering::SeqCst);
            if text.is_empty() {
                warn!("OPoI challenge: inference returned empty text for model {:.8}", model_id_hex);
            } else {
                info!(
                    "OPoI challenge: done for model {:.8} ({} chars) — PoW resumes on next notify",
                    model_id_hex,
                    text.len()
                );
            }
            let line = make_challenge_response_line(&model_id_hex, &nonce_hex, &text);
            if send_channel.blocking_send(line).is_err() {
                warn!("OPoI challenge: send_channel closed, could not deliver response");
            }
            challenge_flag.store(false, Ordering::SeqCst);
        });
    }

    /// Parse the task JSON from a `MiningNotifyWithTask`, store it in `current_task_slot`,
    /// Handles an AiTask dispatched by the bridge. Returns `true` if inference was launched
    /// and PoW has been paused — the caller must NOT call `process_block(Some(...))` in that
    /// case; PoW resumes automatically on the next `mining.notify` after inference completes.
    async fn handle_ai_task(&mut self, job_id: String, task_json: String, miner: &mut MinerManager) -> bool {
        let task: AiTask = match serde_json::from_str(&task_json) {
            Ok(t) => t,
            Err(e) => {
                warn!("OPoI: failed to parse task JSON from bridge: {}", e);
                *self.current_task_slot.lock().await = None;
                return false;
            }
        };

        // Store task for this job so create_block_channel can look up the CID.
        *self.current_task_slot.lock().await = Some(CurrentTask { job_id, task: task.clone() });

        // Skip inference if stable_id is missing (malformed task) or already done/running.
        if task.stable_id.is_empty() {
            return false;
        }
        let already_handled = {
            let cache = self.inference_cache.lock().await;
            cache.results.contains_key(&task.stable_id) || cache.in_progress.contains(&task.stable_id)
        };
        if already_handled {
            return false;
        }

        // Decode model_id hex and check it is ready on disk.
        let model_id_bytes = match hex::decode(&task.model_id_hex) {
            Ok(b) if b.len() == 32 => b,
            _ => {
                warn!("OPoI [{}]: invalid model_id_hex '{}'", task.stable_id, task.model_id_hex);
                return false;
            }
        };
        let mut model_id = [0u8; 32];
        model_id.copy_from_slice(&model_id_bytes);

        if !keryx_miner::slm::is_model_ready(&model_id) {
            warn!("OPoI [{}]: model not ready — inference skipped", task.stable_id);
            return false;
        }

        // Guard against two concurrent inferences (challenge may already hold the GPU).
        if self.challenge_in_flight.swap(true, Ordering::SeqCst) {
            warn!("OPoI AiTask [{}]: inference already in flight, skipping", task.stable_id);
            return false;
        }

        // Pause PoW — running kHeavyHash and SLM inference simultaneously crashes the GPU.
        let miner_flag = miner.opoi_challenge_flag();
        miner_flag.store(true, Ordering::SeqCst);
        miner.process_block(None).await.ok();
        info!("OPoI AiTask [{}]: PoW suspended for GPU inference", task.stable_id);

        // Mark in-progress and spawn the blocking inference + IPFS upload.
        {
            let mut cache = self.inference_cache.lock().await;
            cache.in_progress.insert(task.stable_id.clone());
        }
        let stable_id = task.stable_id.clone();
        let prompt = task.prompt.clone();
        let max_tokens = task.max_tokens;
        let ipfs_url = self.ipfs_url.clone();
        let cache_ref = Arc::clone(&self.inference_cache);
        let challenge_flag = Arc::clone(&self.challenge_in_flight);

        tokio::task::spawn_blocking(move || {
            run_inference_and_upload(model_id, prompt, max_tokens, ipfs_url, stable_id, cache_ref);
            // Clear both flags — PoW resumes on the next mining.notify from the bridge.
            miner_flag.store(false, Ordering::SeqCst);
            challenge_flag.store(false, Ordering::SeqCst);
        });

        // PoW was paused for GPU inference, so the caller must not feed a new block.
        true
    }
}

impl Drop for StratumHandler {
    fn drop(&mut self) {
        self.log_handler.abort();
        self.write_handle.abort();
        self.block_handle.abort()
    }
}

// ── Phase 2 OPoI — blocking inference helpers ────────────────────────────────

/// Runs SLM inference, uploads the result to IPFS, then stores the CID in the cache.
/// Called from `spawn_blocking` — must not call async functions.
fn run_inference_and_upload(
    model_id: [u8; 32],
    prompt: String,
    max_tokens: usize,
    ipfs_url: String,
    stable_id: String,
    cache: InferenceCache,
) {
    let cid_opt = do_inference_and_upload(&model_id, &prompt, max_tokens, &ipfs_url, &stable_id);
    let mut guard = cache.blocking_lock();
    guard.in_progress.remove(&stable_id);
    if let Some(cid) = cid_opt {
        if guard.results.len() >= MAX_INFERENCE_CACHE_SIZE {
            guard.results.clear();
            guard.results.shrink_to_fit();
        }
        guard.results.insert(stable_id, cid);
    }
}

fn make_challenge_response_line(model_id_hex: &str, nonce_hex: &str, result: &str) -> StratumLine {
    StratumLine {
        id: None,
        payload: StratumLinePayload::StratumCommand(StratumCommand::MiningChallengeResponse((
            model_id_hex.to_string(),
            nonce_hex.to_string(),
            BASE64.encode(result.as_bytes()),
        ))),
        jsonrpc: Some("2.0".into()),
        error: None,
    }
}

fn do_inference_and_upload(
    model_id: &[u8; 32],
    prompt: &str,
    max_tokens: usize,
    ipfs_url: &str,
    stable_id: &str,
) -> Option<String> {
    info!("OPoI [{}]: starting SLM inference (max_tokens={})", stable_id, max_tokens);
    let text = keryx_miner::slm::load_and_run_inference(model_id, prompt, max_tokens)?;
    if text.is_empty() {
        warn!("OPoI [{}]: inference returned empty text — skipping IPFS upload", stable_id);
        return None;
    }
    match crate::ipfs::upload_with_recovery(&text, ipfs_url) {
        Ok(cid_bytes) => {
            // Convert raw 34-byte multihash to base58 CIDv0 string via AiResponsePayload helper.
            let cid = keryx_inference::AiResponsePayload::new([0u8; 32], 0, cid_bytes, 0).cid_v0();
            info!("OPoI [{}]: inference complete, IPFS CID={}", stable_id, cid);
            Some(cid)
        }
        Err(e) => {
            warn!("OPoI [{}]: IPFS upload failed: {}", stable_id, e);
            None
        }
    }
}
