use std::{fmt::Debug, time::Duration};

use async_store::ResourceError;
use thiserror::Error;

use crate::{BufferId, CommandTarget, ComputeCommand, DrawCommand, PipelineId, TextureDimensions, TextureId, context::GpuContext};

/// Errors that occur while running gpu copy commands.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq, Error)]
pub enum CopyError {
    /// Resolving the provided `TextureId` failed.
    #[error("resolving texture for copy operation failed: {:?}", err)]
    UnresolvedTexture { id: TextureId, err: ResourceError },

    /// Resolving the provided `BufferId` failed.
    #[error("resolving buffer for copy operation failed: {:?}", err)]
    UnresolvedBuffer { id: BufferId, err: ResourceError },

    /// The provided texture format is currently unsupported.
    #[error("the provided texture format for the copy operation is currently unsupported")]
    UnsupportedFormat(wgpu::TextureFormat),

    /// The provided dimensions of the copy operation is invalid.
    #[error("the provided dimensions of the copy operation is invalid: ({}, {}, {})", .0.width, .0.height, .0.depth)]
    InvalidDimensions(TextureDimensions),

    /// The provided buffer's size is too small to use for the copy operation.
    #[error("expected a buffer of at least size {required}, but was given a buffer of size {actual}")]
    InvalidBufferSize{ required: u64, actual: u64 },
}

/// Errors that occur while running a `DrawCommand` or `ComputeCommand`.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq, Error)]
pub enum ResolveError {
    /// A resource couldn't be resolved before command recording
    #[error("resolution failed due to resource error: {:?}", err)]
    Resource {target: CommandTarget, err: ResourceError },

    /// The configured pipeline does not match the expected type for the command
    #[error("the pipeline provided for the command mismatches the expected type")]
    MismatchedPipeline(PipelineId),

    /// A copy operation error
    #[error("copy operation error: {0}")]
    CopyError(CopyError)
}

impl From<CopyError> for ResolveError {
    fn from(e: CopyError) -> Self {
        Self::CopyError(e)
    }
}

/// Errors that occur when running a `GateExecutor`.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq, Error)]
pub enum GateError {
    /// A resource dependency failed to complete.
    #[error("the command resource with the provided id failed to complete")]
    FailedResource(CommandTarget),

    /// A resource dependency does not exist.
    #[error("the command resource with the provided id could not be found")]
    MissingResource(CommandTarget),

    /// The configured pipeline does not match the expected type for the command
    #[error("the pipeline provided for the command mismatches the expected type")]
    MismatchedPipeline(PipelineId),

    /// Copy operation error
    #[error("an error occured during a copy operation: {0}")]
    CopyError(CopyError)
}

impl From<CopyError> for GateError {
    fn from(copy_err: CopyError) -> Self {
        Self::CopyError(copy_err)
    }
}

/// Represents commands that can submitted and recorded by a `GpuExecutor` implementation.
pub trait GpuCommand: Debug {
    /// Resolve the resources of this `GpuCommand` and check for invalid state.
    /// 
    /// An `Ok(())` signals all resources used by this command are ready and it's safe to call `record()`.
    fn resolve(&mut self, context: &mut GpuContext) -> Result<(), ResolveError>;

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
    GateError(GateError),
    /// A resource required by the command is still pending.
    Pending,
    /// Command recording finished.
    Finished,
}

impl From<Result<(), ResolveError>> for GateRecordingState {
    fn from(record_result: Result<(), ResolveError>) -> Self {
        match record_result {
            Err(resolve_err) => {
                match resolve_err {
                    ResolveError::Resource { target, err } => {
                        match err {
                            ResourceError::Pending => GateRecordingState::Pending,
                            ResourceError::Failed => GateRecordingState::GateError(GateError::FailedResource(target)),
                            ResourceError::Missing => GateRecordingState::GateError(GateError::MissingResource(target))
                        }
                    },
                    ResolveError::MismatchedPipeline(pip_id) => {
                        GateRecordingState::GateError(GateError::MismatchedPipeline(pip_id))
                    },
                    ResolveError::CopyError(copy_err) => GateRecordingState::GateError(copy_err.into())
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

/// Represents the execution phase of gpu operations.
pub trait GpuExecutor {
    type Error; 

    /// Record and run all known gpu commands
    fn run(&mut self, context: &mut GpuContext) -> Result<(), Self::Error>;
}

/// Records and executes gpu commands.
/// 
/// The default `ErrorPolicy` is `StopOnError`. When this policy is set, 
/// command recording only begins once all commands pass dependency resolution.
/// If `ErrorPolicy::ContinueOnError` is set, all commands that are ready are recorded,
/// while the others are skipped. 
/// 
/// in either case, if any command failed dependency resolution, the first error encountered is returned.
/// 
/// This is best used for applications/programs that are driven by a main loop, such as games.
pub struct FrameExecutor {
    commands: Vec<Box<dyn GpuCommand>>,
    policy: ErrorPolicy,
}

impl FrameExecutor {
    pub fn new() -> Self {
        Self {
            commands: Vec::new(),
            policy: ErrorPolicy::StopOnError,
        }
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

    /// Creates a `FrameExecutor` and runs a single draw command with it.
    pub fn render(draw_cmd: DrawCommand, context: &mut GpuContext) {
        let mut executor = FrameExecutor::new();
        executor.add_command(draw_cmd);
        let _ = executor.run(context);
    }

    /// Creates a `FrameExecutor` and runs a single compute command with it.
    pub fn dispatch(compute_cmd: ComputeCommand, context: &mut GpuContext) {
        let mut executor = FrameExecutor::new();
        executor.add_command(compute_cmd);
        let _ = executor.run(context);
    }
}

impl GpuExecutor for FrameExecutor {
    type Error = ResolveError;

    fn run(&mut self, context: &mut GpuContext) -> Result<(), ResolveError> {
        if self.commands.is_empty() { return Ok(()) }

        let mut first_error = None;
        let mut resolved_cmds = Vec::with_capacity(self.commands.len());
        
        for mut cmd in std::mem::take(&mut self.commands) {
            match cmd.resolve(context) {
                Err(e) => match self.policy {
                    ErrorPolicy::StopOnError => return Err(e),
                    ErrorPolicy::ContinueOnError => {
                        if first_error.is_none() {
                            first_error = Some(e);
                        }
                    }
                },
                Ok(_) => resolved_cmds.push(cmd)
            }
        }

        let mut encoder = context.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for mut cmd in std::mem::take(&mut resolved_cmds) {
            cmd.record(&mut encoder, context);
        }
        context.submit_recording(encoder.finish());

        return match first_error {
            Some(e) => Err(e),
            None => Ok(())
        }
    }
}

/// Records and submits gpu commands.
/// 
/// If any command dependency is still pending, this waits a small duration, calls `sync()` on the context, and tries again.
/// The default sync wait duration is 5 milliseconds.
/// 
/// If any command fails dependency resolution (not including pending dependencies), the first error encountered is immediately returned.
/// 
/// This is best used for applications/programs that aren't driven by a main loop.
pub struct GateExecutor {
    commands: Vec<Box<dyn GpuCommand>>,
    pending_wait: Duration,
}

impl GateExecutor {
    pub fn new() -> Self {
        Self {
            commands: Vec::new(),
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
        self.commands.push(Box::new(cmd));
    }
}

impl GpuExecutor for GateExecutor {
    type Error = GateError;

    fn run(&mut self, context: &mut GpuContext) -> Result<(), GateError> {
        if self.commands.is_empty() { return Ok(()) }

        let mut resolved_cmds = Vec::with_capacity(self.commands.len());
        resolved_cmds.resize_with(self.commands.len(), || None);
        
        let mut pending_cmds: Vec<Option<_>> = std::mem::take(&mut self.commands)
            .into_iter()
            .map(Some)
            .collect();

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
        
        let mut encoder = context.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        for cmd in resolved_cmds {
            if let Some(mut cmd) = cmd {
                cmd.record(&mut encoder, context);
            }
        }
        
        context.submit_recording(encoder.finish());

        Ok(())
    }
}
