use std::{cell::RefCell, collections::HashSet, hash::Hash, ops::Deref};
use uuid::Uuid;

use crate::{GpuResource, PipelineId, ShaderId};

/// A handle to a shader module. 
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderHandle {
    /// the raw wgpu shader module resource
    pub inner: wgpu::ShaderModule,
    /// the dependent pipelines that use this shader
    pub dependents: RefCell<HashSet<PipelineId>>,
}

impl Deref for ShaderHandle {
    type Target = wgpu::ShaderModule;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

/// The shader program used in a pipeline.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct ShaderInfo {
    /// The id to the shader module used
    pub id: ShaderId,
    /// Entry function in the shader code
    pub entry: String,
}

/// The method of obtaining the source code for a shader module
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub enum ShaderSource {
    /// Shader code is stored in a file and is loaded at runtime.
    OnDisk(String),
    /// Shader code is embedded in the binary of the driver program / loaded in at compile time
    /// 
    /// Works best with `include_str!()`
    Embedded(String)
}

/// Represents compilable shader source code
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct ShaderProgram {
    pub(crate) source: ShaderSource,
    pub(crate) label: String,
}

impl ShaderProgram {
    /// Create a shader blueprint for shader code stored on disk
    pub fn on_disk(path: impl Into<String>) -> Self {
        Self {
            source: ShaderSource::OnDisk(path.into()),
            label: "shader_from_disk".to_string()
        }
    }

    /// Create a shader blueprint for shader code embedded in the driver binary.
    /// 
    /// This works best with `include_str!()`
    pub fn embedded(source: impl Into<String>) -> Self {
        Self {
            source: ShaderSource::Embedded(source.into()),
            label: "shader_embedded".to_string()
        }
    }

    /// Set the label for gpu profiling of the resultant render pipeline
    pub fn with_label(mut self, label: &str) -> Self {
        self.label = label.to_string();
        self
    }
}

impl GpuResource for ShaderProgram {
    type Id = ShaderId;

    fn create_id(&self) -> Self::Id {
        ShaderId(Uuid::new_v4())
    }
}