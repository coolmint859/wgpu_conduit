use std::ops::Range;

use async_store::ResourceError;
use thiserror::Error;

use crate::*;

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

/// Errors that occur while running gpu buffer mappings.
#[derive(Debug, Clone, Hash, PartialEq, Eq, Error)]
pub enum MapError {
    /// Resolving the provided `BufferId` failed.
    #[error("resolving buffer for map operation failed: {:?}", err)]
    UnresolvedBuffer { id: BufferId, err: ResourceError },

    /// The mapped range for the provided buffer is out of bounds or inverted
    #[error("mapped buffer range out of bounds or inverted; allowed: {allowed:?}; provided {provided:?}")]
    MalformedRange { allowed: Range<u64>, provided: Range<u64> },

    /// No requests were added to the `BufferReader` or `BufferWriter`.
    #[error("no requests exist for the mapping operation")]
    EmptyRequestQueue,

    /// Polling timed out after the map operation. Only occurs if `PollReadType::Poll` is set.
    #[error("polling timed out after the map operation")]
    PollTimeout
}

/// Errors that occur while running a `DrawCommand` or `ComputeCommand`.
#[derive(Debug, Clone, Hash, PartialEq, Eq, Error)]
pub enum FrameExecError {
    /// A resource couldn't be resolved before command recording
    #[error("resolution failed due to resource error: {:?}", err)]
    Resource {target: CommandTarget, err: ResourceError },

    /// The configured pipeline does not match the expected type for the command
    #[error("the pipeline provided for the command mismatches the expected type")]
    MismatchedPipeline(PipelineId),

    /// A copy operation error
    #[error("copy operation error: {0}")]
    CopyError(CopyError),

    /// A buffer map operation error
    #[error("buffer map operation error: {0}")]
    MapError(MapError)
}

impl From<CopyError> for FrameExecError {
    fn from(e: CopyError) -> Self {
        Self::CopyError(e)
    }
}

impl From<MapError> for FrameExecError {
    fn from(e: MapError) -> Self {
        Self::MapError(e)
    }
}

/// Errors that occur when running a `GateExecutor`.
#[derive(Debug, Clone, Hash, PartialEq, Eq, Error)]
pub enum GateExecError {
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
    CopyError(CopyError),

    /// A buffer map operation error
    #[error("buffer map operation error: {0}")]
    MapError(MapError)
}

impl From<CopyError> for GateExecError {
    fn from(e: CopyError) -> Self {
        Self::CopyError(e)
    }
}

impl From<MapError> for GateExecError {
    fn from(e: MapError) -> Self {
        Self::MapError(e)
    }
}