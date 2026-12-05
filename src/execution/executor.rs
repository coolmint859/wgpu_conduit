use async_store::ResourceError;

use crate::{CommandError, DrawCommand, context::GpuContext, execution::GpuCommand};

/// Represents errors that occur when running a `GateExecutor`.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum GateError {
    /// A resource dependency failed to complete.
    Failed,
    /// A resource dependency does not exist.
    Missing
}

/// Represents the execution phase of gpu operations.
pub trait GpuExecutor {
    type Error; 

    /// Record and run all known gpu commands
    fn run(&mut self, context: &mut GpuContext) -> Result<(), Self::Error>;
}

/// Records and executes gpu commands.
/// 
/// If any command dependency is in a state other than `Ready`, the command is skipped. 
pub struct FrameExecutor {
    commands: Vec<Box<dyn GpuCommand>>,
    recordings: Vec<wgpu::CommandBuffer>,
}

impl FrameExecutor {
    pub fn new() -> Self {
        Self {
            commands: Vec::new(),
            recordings: Vec::new()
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

    /// Record all known commands into a command buffer. This resets the command queue.
    pub fn record(&mut self, context: &GpuContext) -> Result<(), CommandError>{
        let mut encoder = context.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());

        let commands = std::mem::take(&mut self.commands);

        // println!("commands: {}", commands.len());
        for mut cmd in commands {
            cmd.record(&mut encoder, context)?;
        }

        self.recordings.push(encoder.finish());

        Ok(())
    }

    /// Record and submit all known commands to be executed on the gpu
    pub fn record_and_submit(&mut self, context: &mut GpuContext) -> Result<(), CommandError>{
        self.record(context)?;
        self.run(context)?;

        Ok(())
    }

    /// Creates a executor and executes a single draw command with it.
    pub fn execute_draw(draw_cmd: DrawCommand, context: &mut GpuContext) {
        let mut executor = FrameExecutor::new();
        executor.add_command(draw_cmd);
        let _ = executor.record_and_submit(context);
    }
}

impl GpuExecutor for FrameExecutor {
    type Error = ResourceError;

    fn run(&mut self, context: &mut GpuContext) -> Result<(), ResourceError> {
        context.gpu.queue.submit(std::mem::take(&mut self.recordings));

        Ok(())
    }
}

/// Records and submits gpu commands.
/// 
/// If a command dependency is still pending, this waits a small amount of time, calls `sync()` on the context, and tries again.
/// 
/// This is best used for applications/programs that aren't driven by a main loop.
pub struct GateExecutor {
    
}
