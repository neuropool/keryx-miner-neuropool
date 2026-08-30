use super::*;

pub(super) const USER_ROUTE: u64 = 0;
pub(super) const DRAIN_TIME: Duration = Duration::from_secs(5);
pub(super) const RETRY_DELAY: Duration = Duration::from_secs(30);

#[derive(Clone)]
pub(super) struct SubmitRoute {
    pub sender: Sender<StratumLine>,
    pub worker: String,
}

pub(super) type SubmitRoutes = Arc<Mutex<HashMap<u64, SubmitRoute>>>;

pub(super) struct DevSession {
    pub route_id: u64,
    pub sender: Sender<StratumLine>,
    pub stream: Pin<Box<dyn Stream<Item = Result<StratumLine, NewLineJsonCodecError>>>>,
    pub draining_until: Option<Instant>,
    pub last_job_at: Instant,
    writer: JoinHandle<Result<(), NewLineJsonCodecError>>,
    target: Uint256,
    nonce_mask: u64,
    nonce_fixed: u64,
}

pub(super) fn devfund_window(counter: u16, percent: u16) -> bool {
    percent > 0 && counter < percent.min(10_000)
}

impl DevSession {
    pub async fn connect(address: &str, worker: &str, route_id: u64, ids: &AtomicU32) -> Result<Self, Error> {
        let socket = tokio::time::timeout(Duration::from_secs(5), TcpStream::connect(address)).await??;
        let (sink, stream) = Framed::new(socket, NewLineJsonCodec::new()).split();
        let (sender, receiver) = mpsc::channel::<StratumLine>(3);
        let writer = tokio::spawn(async move { ReceiverStream::new(receiver).map(Ok).forward(sink).await });
        let session = Self {
            route_id,
            sender,
            stream: Box::pin(stream),
            writer,
            draining_until: None,
            last_job_at: Instant::now(),
            target: Uint256::default(),
            nonce_mask: u64::MAX,
            nonce_fixed: 0,
        };
        for command in [
            StratumCommand::Subscribe(MiningSubscribe::MiningSubscribeOptions((
                format!("{}/{}", env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION")),
                KERYX_STRATUM_DAA_CAPABILITY.into(),
            ))),
            StratumCommand::Authorize((worker.into(), "x".into())),
        ] {
            session
                .sender
                .send(StratumLine {
                    id: Some(ids.fetch_add(1, Ordering::SeqCst)),
                    payload: StratumLinePayload::StratumCommand(command),
                    jsonrpc: None,
                    error: None,
                })
                .await?;
        }
        Ok(session)
    }

    pub async fn handle_message(&mut self, msg: StratumLine, stats: &ShareStats) -> Result<Option<BlockSeed>, Error> {
        match msg {
            StratumLine { id: Some(id), error: Some(StratumError(code, message, _)), .. } => {
                let Some(job) = stats.take_pending_share(id, self.route_id).await else {
                    return Err(format!("Dev-fee request {id} rejected: {message}").into());
                };
                match code {
                    ErrorCode::JobNotFound => {
                        stats.stale.fetch_add(1, Ordering::SeqCst);
                    }
                    ErrorCode::DuplicateShare => {
                        stats.duplicate.fetch_add(1, Ordering::SeqCst);
                    }
                    ErrorCode::Unauthorized | ErrorCode::NotSubscribed => return Err(message.into()),
                    _ => {
                        stats.low_diff.fetch_add(1, Ordering::SeqCst);
                    }
                }
                warn!("Dev-fee share {job} rejected: {message}");
            }
            StratumLine {
                id: Some(id), payload: StratumLinePayload::StratumResult { result }, error: None, ..
            } => match result {
                StratumResult::Subscribe((_, extranonce, size)) => {
                    (self.nonce_mask, self.nonce_fixed) = nonce_range(&extranonce, size)?;
                }
                StratumResult::Plain(Some(true)) | StratumResult::Eth((true, _)) => {
                    if stats.take_pending_share(id, self.route_id).await.is_some() {
                        stats.accepted.fetch_add(1, Ordering::SeqCst);
                    }
                }
                _ => return Err("Dev-fee request rejected".into()),
            },
            StratumLine { payload: StratumLinePayload::StratumCommand(command), error: None, .. } => match command {
                StratumCommand::SetExtranonce(SetExtranonce::SetExtranoncePlain((prefix, size))) => {
                    (self.nonce_mask, self.nonce_fixed) = nonce_range(&prefix, size)?;
                }
                StratumCommand::MiningSetDifficulty((difficulty,)) => {
                    self.target = difficulty_to_target(difficulty)?;
                }
                StratumCommand::MiningNotify(notify) if self.draining_until.is_none() => {
                    let job = MiningJob::try_from(notify)?;
                    self.last_job_at = Instant::now();
                    return Ok(Some(PartialBlock {
                        route_id: self.route_id,
                        id: job.id,
                        header_hash: job.header_hash,
                        timestamp: job.timestamp,
                        daa_score: job.daa_score,
                        nonce: 0,
                        target: effective_target(self.target, job.block_bits)?,
                        nonce_mask: self.nonce_mask,
                        nonce_fixed: self.nonce_fixed,
                        hash: None,
                        pom_proof: Vec::new(),
                    }));
                }
                _ => {}
            },
            _ => return Err("Invalid dev-fee Stratum message".into()),
        }
        Ok(None)
    }
}

impl Drop for DevSession {
    fn drop(&mut self) {
        self.writer.abort();
    }
}
