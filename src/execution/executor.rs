use std::{fmt::Debug, ops::Range, time::Duration};

use async_store::ResourceError;

use crate::{BufferId, BufferMapHandler, ComputeCommand, DrawCommand, GateExecError, FrameExecError, context::GpuContext};

/// Represents commands that can submitted and recorded by a `GpuExecutor` implementation.
pub trait GpuCommand: Debug {
    /// Resolve the resources of this `GpuCommand` and check for invalid state.
    /// 
    /// An `Ok(())` signals all resources used by this command are ready and it's safe to call `record()`.
    fn resolve(&mut self, context: &mut GpuContext) -> Result<(), FrameExecError>;

    /// Record this command using the provided encoder in the provided `GpuContext`
    /// 
    /// It's assumed that upon calling this method that all resources needed by the command are ready, however for commands 
    /// that are unrelated but recorded with the same executor, this isn't strictly necessary.
    /// It's good practice however to resolve resources in `resolve()`, letting the executor propagate any errors.
    /// 
    /// All commands provided by `wgpu_conduit` store the handles of the resolved resources when `resolve()` is called, 
    /// and then releases them when `record()` is called. This is to ensure there is no stale state between command encodings.
    fn record(&mut self, encoder: &mut wgpu::CommandEncoder, context: &GpuContext);
}

/// State for a command recording operation run by a `GateExecutor`
pub enum GateRecordingState {
    /// An error occurred during command recording.
    GateError(GateExecError),
    /// A resource required by the command is still pending.
    Pending,
    /// Command recording finished.
    Finished,
}

impl From<Result<(), FrameExecError>> for GateRecordingState {
    fn from(record_result: Result<(), FrameExecError>) -> Self {
        match record_result {
            Err(resolve_err) => {
                match resolve_err {
                    FrameExecError::Resource { target, err } => {
                        match err {
                            ResourceError::Pending => GateRecordingState::Pending,
                            ResourceError::Failed => GateRecordingState::GateError(GateExecError::FailedResource(target)),
                            ResourceError::Missing => GateRecordingState::GateError(GateExecError::MissingResource(target))
                        }
                    },
                    FrameExecError::MismatchedPipeline(pip_id) => {
                        GateRecordingState::GateError(GateExecError::MismatchedPipeline(pip_id))
                    },
                    FrameExecError::CopyError(copy_err) => GateRecordingState::GateError(copy_err.into()),
                    FrameExecError::MapError(map_err) => GateRecordingState::GateError(map_err.into())
                }
            },
            Ok(()) => GateRecordingState::Finished
        }
    }
}

/// Determines how a `GpuExecutor` handles the control flow when an error occurs during command recording.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum ErrorPolicy {
    /// Stop recording on the first error encountered.
    StopOnError,
    /// Skip recording a failed command, but otherwise record any remaining commands. 
    ContinueOnError
}

/// The `wgpu::PollType` for buffer read operations.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum PollReadType {
    /// Corresponds to `wgpu::PollType::Poll`. This is best used with `FrameExecutor`s.
    Poll,
    /// Corresponds to `wgpu::PollType::Wait`. This is best used with `GateExecutor`s.
    Wait(Option<Duration>)
}

impl From<PollReadType> for wgpu::PollType {
    fn from(ty: PollReadType) -> Self {
        match ty {
            PollReadType::Poll => wgpu::PollType::Poll,
            PollReadType::Wait(timeout) => wgpu::PollType::Wait { 
                submission_index: None, 
                timeout 
            }
        }
    }
}

/// Represents the execution phase of gpu operations.
pub trait GpuExecutor {
    type Error; 

    /// Execute all known gpu commands and issue buffer read/write operations (if any)
    fn run(&mut self, context: &mut GpuContext) -> Result<(), Self::Error>;
}

/// Records and executes gpu commands and maps buffer read/write operations. 
/// 
/// `FrameExecutor`s are best used for applications/programs that are driven by a main loop, such as games.
/// 
/// ### ErrorPolicies
/// `run()` can return an error for many different reasons. The most common ones are due to a resource being unavailable because it's still pending.
/// For this reason, you can set an `ErrorPolicy`, which determines when `run()` returns the error.
/// 
/// The default `ErrorPolicy` is `StopOnError`. When this policy is set, 
/// command recording only begins once all commands pass dependency resolution.
/// If `ErrorPolicy::ContinueOnError` is set, all commands that are ready are recorded,
/// while the others are skipped. 
/// 
/// ### Polling and buffer read/write operations
/// `FrameExecutor` can also be used for buffer read/writes. This is done internally through `wgpu::Buffer::map_async()`.
/// You can set how the executor polls the device after reading operations are issued with `PollReadType`.
/// 
/// The default poll type for buffer reads is `PollReadType::Poll`. 
/// With this set, it's not guaranteed that the read requests will occur this frame, 
/// however they will occur eventually so long as the map operation is successful.
///
/// If you set the poll type to `PollReadType::Wait`, 
/// `run()` will block the main thread until the gpu completes command execution 
/// (after which read operations are guaranteed to have occurred), 
/// or until a timeout occurs.
/// 
/// For write operations, the `FrameExecutor` blocks the main thread until writing is complete (only if there is any write requests). 
/// This ensures that a map operation only occurs while the gpu is not active.
/// 
/// Polling in either case only occurs if there is at least one read/write request.
pub struct FrameExecutor {
    commands: Vec<Box<dyn GpuCommand>>,
    map_handler: BufferMapHandler,
    poll_read: PollReadType,
    policy: ErrorPolicy,
}

impl FrameExecutor {
    pub fn new() -> Self {
        Self {
            commands: Vec::new(),
            map_handler: BufferMapHandler::new(),
            poll_read: PollReadType::Poll,
            policy: ErrorPolicy::StopOnError,
        }
    }

    /// Set the error policy for the executor. The default is `ErrorPolicy::StopOnError`.
    pub fn with_error_policy(mut self, policy: ErrorPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Set the poll type for this `FrameExecutor`.
    pub fn with_poll_type(mut self, poll_type: PollReadType) -> Self {
        self.set_poll_type(poll_type);
        self
    }

    /// Set the poll type for this `FrameExecutor`.
    pub fn set_poll_type(&mut self, poll_type: PollReadType) {
        self.poll_read = poll_type;
    }

    /// Add a command to the executor.
    /// 
    /// Commands are executed in the order they are added. This is identical to how render and compute passes are executed in a `wgpu::CommandBuffer` when passed into `Queue::submit()`.
    pub fn with_command(mut self, cmd: impl GpuCommand + 'static) -> Self {
        self.add_command(cmd);
        self
    }

    /// Add a command to the executor.
    /// 
    /// Commands are executed in the order they are added. This is identical to how render and compute passes are executed in a `wgpu::CommandBuffer` when passed into `Queue::submit()`.
    fn add_command(&mut self, cmd: impl GpuCommand + 'static) {
        self.commands.push(Box::new(cmd));
    }

    /// Add a buffer read operation for the provided range.
    /// 
    /// `on_map` is called in `FrameExecutor::run()` only under these conditions:
    /// - Command submission occurs (`wgpu::Queue::submit()` is called)
    /// - Resolving the buffer and request verification is successful
    /// - Mapping the buffer is successful.
    pub fn with_buffer_read<F>(mut self, id: BufferId, range: Range<u64>, on_map: F) -> Self 
    where F: FnOnce(&[u8]) + Send + 'static
    {
        self.add_buffer_read(id, range, on_map);
        self
    }

    /// Add a buffer read operation for the provided range.
    /// 
    /// `on_map` is called in `FrameExecutor::run()` only under these conditions:
    /// - Command submission occurs (`wgpu::Queue::submit()` is called)
    /// - Resolving the buffer and request verification is successful
    /// - Mapping the buffer is successful.
    pub fn add_buffer_read<F>(&mut self, id: BufferId, range: Range<u64>, on_map: F) 
    where F: FnOnce(&[u8]) + Send + 'static
    {
        self.map_handler.request_read(id, range, on_map);
    }

    /// Creates a `FrameExecutor` and runs a single draw command with it.
    /// 
    /// Returns the first error encountered if command resolution failed.
    pub fn render(
        draw_cmd: DrawCommand, 
        context: &mut GpuContext
    ) -> Result<(), FrameExecError> {
        let mut executor = FrameExecutor::new();
        executor.add_command(draw_cmd);
        executor.run(context)
    }

    /// Creates a `FrameExecutor` and runs a single compute command with it.
    /// 
    /// Returns the first error encountered if command resolution failed.
    pub fn dispatch(
        compute_cmd: ComputeCommand, 
        context: &mut GpuContext
    ) -> Result<(), FrameExecError> {
        let mut executor = FrameExecutor::new();
        executor.add_command(compute_cmd);
        executor.run(context)
    }
}

impl GpuExecutor for FrameExecutor {
    type Error = FrameExecError;

    fn run(&mut self, context: &mut GpuContext) -> Result<(), FrameExecError> {
        let mut first_error = Ok(());
        let mut resolved_cmds = Vec::with_capacity(self.commands.len());
        
        for mut cmd in std::mem::take(&mut self.commands) {
            match cmd.resolve(context) {
                Err(e) => match self.policy {
                    ErrorPolicy::StopOnError => return Err(e),
                    ErrorPolicy::ContinueOnError => {
                        if first_error.is_ok() {
                            first_error = Err(e);
                        }
                    }
                },
                Ok(_) => resolved_cmds.push(cmd)
            }
        }

        let gpu = context.gpu_handle();

        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for mut cmd in std::mem::take(&mut resolved_cmds) {
            cmd.record(&mut encoder, context);
        }
        gpu.queue.submit([encoder.finish()]);

        match self.map_handler.read_buffers(context, self.poll_read) {
            Err(e) => match self.policy {
                ErrorPolicy::StopOnError => return Err(e.into()),
                ErrorPolicy::ContinueOnError => {
                    if first_error.is_ok() {
                        first_error = Err(e.into())
                    }
                }
            },
            Ok(()) => {}
        };

        first_error
    }
}

/// Records and submits gpu commands and maps buffer read/write operations. This is best used for applications/programs that aren't driven by a main loop.
/// 
/// When `run()` is called, if any command dependency is still pending, this waits a small duration, calls `sync()` on the context, and tries again.
/// The default wait duration is 5 milliseconds. If any command does not pass resolution, not including pending resources, 
/// the first error encountered is immediately returned and no recordings are made or submitted.
/// 
/// ### Polling and buffer read/write operations
/// `GateExecutor`s can also be used for buffer read/writes. This is done internally through `wgpu::Buffer::map_async()`.
/// You can set how the executor polls the device after reading operations are issued with `PollReadType`.
/// 
/// The default poll type for buffer reads is `PollReadType::Wait`. 
/// With this set, `run()` will block the main thread until the gpu completes command execution 
/// (after which read operations are guaranteed to have occurred), 
/// or until a timeout occurs.
///
/// If you set the poll type to `PollReadType::Poll`, it's not guaranteed that read operations will occur by the time `run()` finishes.
/// Therefore only use this if you plan to run the program longer than the executor lives - this is uncommon for this executor's use case,
/// so it's unlikely you will need to change it, but the option is there.
/// 
/// For write operations, the `GateExecutor` blocks the main thread until writing is complete (only if there is any write requests). 
/// This ensures that a map operation only occurs while the gpu is not active.
/// 
/// Polling in either case only occurs if there is at least one read/write request.
pub struct GateExecutor {
    commands: Vec<Option<Box<dyn GpuCommand>>>,
    map_handler: BufferMapHandler,
    poll_read: PollReadType,
    pending_wait: Duration,
}

impl GateExecutor {
    pub fn new() -> Self {
        Self {
            commands: Vec::new(),
            map_handler: BufferMapHandler::new(),
            poll_read: PollReadType::Wait(Some(Duration::from_millis(100))),
            pending_wait: Duration::from_millis(5),
        }
    }

    /// Set the  wait time duration between calls to `sync()` on the `GpuContext` after any command reports a resource is still `Pending`.
    pub fn with_pending_wait(mut self, timer: Duration) -> Self {
        self.set_pending_wait(timer);
        self
    }

    /// Set the wait time duration between calls to `sync()` on the `GpuContext` after any command reports a resource is still `Pending`.
    pub fn set_pending_wait(&mut self, timer: Duration) {
        self.pending_wait = timer;
    }

    /// Set the poll type for this `GateExecutor`.
    pub fn with_poll_type(mut self, poll_type: PollReadType) -> Self {
        self.set_poll_type(poll_type);
        self
    }

    /// Set the poll type for this `GateExecutor`.
    pub fn set_poll_type(&mut self, poll_type: PollReadType) {
        self.poll_read = poll_type;
    }

    /// Add a command to the executor. 
    /// 
    /// Commands are executed in the order they are added. This is identical to how `wgpu::CommandBuffer`s are handled when passed into `Queue::submit()`.
    pub fn with_command(mut self, cmd: impl GpuCommand + 'static) -> Self {
        self.add_command(cmd);
        self
    }

    /// Add a command to the executor.
    /// 
    /// Commands are executed in the order they are added. This is identical to how `wgpu::CommandBuffer`s are handled when passed into `Queue::submit()`.
    fn add_command(&mut self, cmd: impl GpuCommand + 'static) {
        self.commands.push(Some(Box::new(cmd)));
    }

    /// Add a buffer read operation for the provided range.
    /// 
    /// `on_map` is called in `GateExecutor::run()` only under these conditions:
    /// - Command submission occurs (`wgpu::Queue::submit()` is called)
    /// - Resolving the buffer and request verification is successful
    /// - Mapping the buffer is successful.
    pub fn with_buffer_read<F>(mut self, id: BufferId, range: Range<u64>, on_map: F) -> Self 
    where F: FnOnce(&[u8]) + Send + 'static
    {
        self.add_buffer_read(id, range, on_map);
        self
    }

    /// Add a buffer read operation for the provided range.
    /// 
    /// `on_map` is called in `GateExecutor::run()` only under these conditions:
    /// - Command submission occurs (`wgpu::Queue::submit()` is called)
    /// - Resolving the buffer and request verification is successful
    /// - Mapping the buffer is successful.
    pub fn add_buffer_read<F>(&mut self, id: BufferId, range: Range<u64>, on_map: F) 
    where F: FnOnce(&[u8]) + Send + 'static
    {
        self.map_handler.request_read(id, range, on_map);
    }
}

impl GpuExecutor for GateExecutor {
    type Error = GateExecError;

    fn run(&mut self, context: &mut GpuContext) -> Result<(), GateExecError> {
        let mut resolved_cmds = Vec::new();
        resolved_cmds.resize_with(self.commands.len(), || None);
        let mut pending_cmds = std::mem::take(&mut self.commands);

        while resolved_cmds.iter().any(Option::is_none) {
            let mut any_pending = false;
            for (i, cmd_opt) in pending_cmds.iter_mut().enumerate() {
                let Some(mut cmd) = cmd_opt.take() else {
                    continue;
                };

                match cmd.resolve(context).into() {
                    GateRecordingState::GateError(e) => return Err(e),
                    GateRecordingState::Finished => {
                        resolved_cmds[i] = Some(cmd);
                    },
                    GateRecordingState::Pending => {
                        *cmd_opt = Some(cmd);
                        any_pending = true;
                    }
                }
            }

            if any_pending {
                std::thread::sleep(self.pending_wait);
                context.sync();
            }
        }
        
        let gpu = context.gpu_handle();
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for cmd in resolved_cmds {
            if let Some(mut cmd) = cmd {
                cmd.record(&mut encoder, context);
            }
        }
        gpu.queue.submit([encoder.finish()]);

        self.map_handler.read_buffers(context, self.poll_read)?;

        Ok(())
    }
}
