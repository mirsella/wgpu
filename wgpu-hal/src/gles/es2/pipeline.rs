use alloc::{
    format,
    string::{String, ToString as _},
    sync::{Arc, Weak},
    vec,
    vec::Vec,
};
use core::{ops::Range, sync::atomic};

use glow::HasContext as _;
use naga::ShaderStage;
use parking_lot::Mutex;

use super::{
    device::PipelineLayout, glsl, state::MAX_ATTRIBUTES, stream, ProgramCache, ShaderModule, Shared,
};
use crate::gles::{conv, BlendDesc, VertexAttribKind};
use crate::PipelineError;

/// Returns the message of the driver on failure.
pub(super) unsafe fn link_program(
    gl: &glow::Context,
    vertex_shader: &str,
    fragment_shader: &str,
    attributes: &[(u32, String)],
) -> Result<glow::Program, String> {
    let program = unsafe { gl.create_program() }?;
    let mut messages = String::new();
    for (stage, source) in [
        (glow::VERTEX_SHADER, vertex_shader),
        (glow::FRAGMENT_SHADER, fragment_shader),
    ] {
        let shader = unsafe { gl.create_shader(stage) }?;
        unsafe { gl.shader_source(shader, source) };
        unsafe { gl.compile_shader(shader) };
        if !unsafe { gl.get_shader_compile_status(shader) } {
            messages += &unsafe { gl.get_shader_info_log(shader) };
            messages += source;
        }
        unsafe { gl.attach_shader(program, shader) };
        // The program keeps it alive.
        unsafe { gl.delete_shader(shader) };
    }
    for &(location, ref name) in attributes {
        unsafe { gl.bind_attrib_location(program, location, name) };
    }
    unsafe { gl.link_program(program) };
    if unsafe { gl.get_program_link_status(program) } {
        return Ok(program);
    }
    messages += &unsafe { gl.get_program_info_log(program) };
    unsafe { gl.delete_program(program) };
    Err(messages)
}

/// Where bind groups have a resource.
#[derive(Clone, Copy, Debug)]
pub(super) struct Slot {
    pub group: usize,
    pub index: usize,
}

/// A texture that a program reads. Its place in the list of them is its unit.
#[derive(Debug)]
pub(super) struct TextureSlot {
    pub texture: Slot,
    /// Missing if shaders only read the size.
    pub sampler: Option<Slot>,
    /// The uniforms with its width and height, at most one for each stage.
    pub sizes: Vec<glow::UniformLocation>,
}

/// The uniform that a program has instead of a uniform block, see [`glsl::UniformBlock`].
#[derive(Debug)]
pub(super) struct UniformBlock {
    pub slot: Slot,
    location: glow::UniformLocation,
    /// Which bytes of the block it holds.
    pub range: Range<usize>,
    integers: Vec<u32>,
    /// The bytes that it was set from. Empty before the first draw.
    bytes: Vec<u8>,
    /// Where they came from.
    pub source: Option<UniformSource>,
}

#[derive(Debug, PartialEq)]
pub(super) struct UniformSource {
    /// Tells apart what a buffer held before and after a write.
    pub write_count: u64,
    pub address: usize,
    pub offset: usize,
}

impl UniformBlock {
    /// Sets the uniform if `bytes` are new. The program has to be in use.
    pub unsafe fn set(&mut self, gl: &glow::Context, bytes: &[u8]) {
        if self.bytes == bytes {
            return;
        }
        self.bytes.clear();
        self.bytes.extend_from_slice(bytes);
        let mut values = bytemuck::pod_collect_to_vec::<u8, f32>(bytes);
        for &index in &self.integers {
            if let Some(value) = values.get_mut(index as usize) {
                *value = value.to_bits() as i32 as f32;
            }
        }
        // The end of the last vector may be missing in the buffer.
        values.resize(self.range.len() / 4, 0.0);
        unsafe { gl.uniform_4_f32_slice(Some(&self.location), &values) };
    }
}

/// The values of uniforms, which GL keeps for each program.
#[derive(Debug)]
pub(super) struct Values {
    pub blocks: Vec<UniformBlock>,
    /// The size of each texture.
    pub sizes: Vec<Option<[f32; 2]>>,
}

#[derive(Debug)]
pub(super) struct Program {
    pub raw: glow::Program,
    pub vertex_index: Option<u32>,
    pub instance_index: Option<u32>,
    pub textures: Vec<TextureSlot>,
    /// The locations of the vertex attributes that the driver kept, as bits.
    attributes: u32,
    pub values: Mutex<Values>,
}

/// What pipelines have to have in common to share a program.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct ProgramKey {
    vertex_shader: String,
    fragment_shader: String,
    /// The bindings, which are not in the sources.
    layout: Vec<usize>,
}

pub(super) type Programs = naga::FastHashMap<ProgramKey, Weak<Program>>;

impl Program {
    unsafe fn new(
        gl: &glow::Context,
        layout: &PipelineLayout,
        shaders: [glsl::Shader; 2],
        attributes: &[(u32, String)],
        driver: &str,
        cache: Option<&ProgramCache>,
    ) -> Result<Self, String> {
        let sources = shaders.each_ref().map(|shader| &*shader.source);
        let link = || unsafe { link_program(gl, sources[0], sources[1], attributes) };
        let key = || format!("{driver}\0{}\0{}\0{attributes:?}", sources[0], sources[1]);
        let raw = match cache {
            Some(cache) => unsafe { cache.get_or_link(gl, key().into_bytes(), link) },
            None => link(),
        }?;
        let location = |name: &str| unsafe { gl.get_uniform_location(raw, name) };
        let attribute = |name: &str| unsafe { gl.get_attrib_location(raw, name) };

        let vertex_index = attribute(glsl::VERTEX_INDEX);
        let instance_index = attribute(glsl::INSTANCE_INDEX);
        let mut active = 0;
        for index in 0..unsafe { gl.get_active_attributes(raw) } {
            let location = unsafe { gl.get_active_attribute(raw, index) }
                .and_then(|active| attribute(&active.name))
                .expect("active attributes have a location");
            active |= 1 << location;
        }
        // The numbers may have the location of an attribute that the shader does not declare.
        for location in [vertex_index, instance_index].into_iter().flatten() {
            active &= !(1 << location);
        }

        unsafe { gl.use_program(Some(raw)) };
        let mut blocks = Vec::new();
        let mut textures: Vec<(naga::ResourceBinding, TextureSlot)> = Vec::new();
        for shader in shaders {
            for block in shader.uniforms {
                // The driver drops uniforms that change nothing.
                let Some(location) = location(&format!("{}[0]", block.name)) else {
                    continue;
                };
                blocks.push(UniformBlock {
                    slot: layout.slot(block.binding),
                    location,
                    range: block.vectors.start as usize * 16..block.vectors.end as usize * 16,
                    integers: block.integers,
                    bytes: Vec::new(),
                    source: None,
                });
            }
            for texture in shader.textures {
                let known = textures
                    .iter()
                    .position(|(binding, _)| *binding == texture.binding);
                let unit = known.unwrap_or_else(|| {
                    let slot = TextureSlot {
                        texture: layout.slot(texture.binding),
                        sampler: None,
                        sizes: Vec::new(),
                    };
                    textures.push((texture.binding, slot));
                    textures.len() - 1
                });
                let slot = &mut textures[unit].1;
                slot.sampler = texture
                    .sampler
                    .map(|binding| layout.slot(binding))
                    .or(slot.sampler);
                slot.sizes.extend(location(&texture.size_name()));
                let uniform = location(&texture.name);
                unsafe { gl.uniform_1_i32(uniform.as_ref(), unit as i32) };
            }
        }
        Ok(Self {
            raw,
            vertex_index,
            instance_index,
            attributes: active,
            values: Mutex::new(Values {
                blocks,
                sizes: vec![None; textures.len()],
            }),
            textures: textures.into_iter().map(|(_, slot)| slot).collect(),
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Attribute {
    pub location: u32,
    pub buffer: usize,
    pub stride: u32,
    pub is_instanced: bool,
    pub offset: u32,
    pub count: i32,
    pub format: u32,
    pub normalized: bool,
}

/// The state that a pipeline sets, and what its draws need.
#[derive(Debug)]
pub(super) struct Pipeline {
    pub program: Arc<Program>,
    /// The ones that the program reads.
    pub attributes: Vec<Attribute>,
    /// The vertices of draws with several instances.
    pub stream: stream::Layout,
    /// Whether instances differ in more than their number.
    pub has_instance_data: bool,

    pub topology: u32,
    pub front_face: u32,
    pub cull_face: Option<u32>,
    /// The compare function, and whether draws write their depth.
    pub depth: Option<(u32, bool)>,
    pub blend: Option<BlendDesc>,
    pub color_mask: [bool; 4],

    has_refused: atomic::AtomicBool,
}

impl Pipeline {
    /// Logs why a draw is left out. Only once, because it comes back with each frame.
    pub fn refuse_draw(&self, reason: &str) {
        if !self.has_refused.swap(true, atomic::Ordering::Relaxed) {
            log::error!("A draw is left out: {reason}");
        }
    }
}

#[derive(Debug)]
pub struct RenderPipeline(pub(super) Arc<Pipeline>);

type Descriptor<'a> =
    crate::RenderPipelineDescriptor<'a, PipelineLayout, ShaderModule, ProgramCache>;

impl RenderPipeline {
    pub(super) unsafe fn new(shared: &Shared, desc: &Descriptor) -> Result<Self, PipelineError> {
        let unsupported = |what: &str| {
            let message = format!("OpenGL ES 2.0 does not implement {what}");
            PipelineError::Linkage(wgt::ShaderStages::VERTEX_FRAGMENT, message)
        };
        let crate::VertexProcessor::Standard {
            vertex_buffers,
            ref vertex_stage,
        } = desc.vertex_processor
        else {
            return Err(unsupported("mesh shaders"));
        };

        let mut attributes = Vec::new();
        let mut names = Vec::new();
        let mut wide_attributes = [0; MAX_ATTRIBUTES];
        let declared = vertex_buffers.iter().flat_map(|layout| layout.attributes);
        let declared = declared.fold(0, |bits, a| bits | 1 << a.shader_location);
        let mut free = (0..MAX_ATTRIBUTES as u32).filter(|location| declared & 1 << location == 0);
        for (buffer, layout) in vertex_buffers.iter().enumerate() {
            for attribute in layout.attributes {
                let format = conv::describe_vertex_format(attribute.format);
                if layout.array_stride == 0 {
                    return Err(unsupported("one element for all vertices"));
                }
                let (count, element) = match format.element_format {
                    // Shaders put the halves of 32-bit integers together.
                    glow::INT | glow::UNSIGNED_INT => {
                        wide_attributes[attribute.shader_location as usize] =
                            format.element_count as usize;
                        (2 * format.element_count, glow::UNSIGNED_SHORT)
                    }
                    element @ (glow::FLOAT | glow::UNSIGNED_BYTE | glow::SHORT)
                        if format.element_count <= 4 =>
                    {
                        (format.element_count, element)
                    }
                    _ => return Err(unsupported(&format!("{:?}", attribute.format))),
                };
                let [first_name, second_name] = glsl::attribute_names(attribute.shader_location);
                let mut push = |location, name, offset, count| {
                    names.push((location, name));
                    attributes.push(Attribute {
                        location,
                        buffer,
                        stride: layout.array_stride as u32,
                        is_instanced: layout.step_mode == wgt::VertexStepMode::Instance,
                        offset: attribute.offset as u32 + offset,
                        count,
                        format: element,
                        normalized: matches!(format.attrib_kind, VertexAttribKind::Float),
                    });
                };
                push(attribute.shader_location, first_name, 0, count.min(4));
                if count > 4 {
                    let location = free.next().ok_or(unsupported("so many attributes"))?;
                    push(location, second_name, 8, count - 4);
                }
            }
        }

        let vertex_shader = write_shader(
            shared,
            ShaderStage::Vertex,
            vertex_stage,
            &wide_attributes,
            false,
        )?;
        let Some(ref fragment_stage) = desc.fragment_stage else {
            return Err(unsupported("pipelines without a fragment shader"));
        };
        let target = desc.color_targets.iter().flatten().next();
        let encodes = target.is_some_and(|target| target.format.is_srgb());
        let fragment_shader =
            write_shader(shared, ShaderStage::Fragment, fragment_stage, &[], encodes)?;
        let shaders = [vertex_shader, fragment_shader];
        let program = unsafe { find_program(shared, desc.layout, shaders, &names, desc.cache) }?;

        attributes.retain(|attribute| program.attributes & 1 << attribute.location != 0);
        let stream =
            stream::Layout::new(&attributes, [program.vertex_index, program.instance_index]);
        let has_instance_data = attributes.iter().any(|attribute| attribute.is_instanced);
        let topology = conv::map_primitive_topology(desc.primitive.topology);
        if has_instance_data && !matches!(topology, glow::POINTS | glow::LINES | glow::TRIANGLES) {
            return Err(unsupported("strips with data for each instance"));
        }
        if desc.primitive.strip_index_format.is_some() {
            return Err(unsupported("strips that an index can start anew"));
        }
        let blend = target.and_then(|target| target.blend.as_ref());
        let blend = blend.map(conv::map_blend);
        let equations = blend
            .iter()
            .flat_map(|b| [b.color.equation, b.alpha.equation]);
        if equations
            .into_iter()
            .any(|e| matches!(e, glow::MIN | glow::MAX))
        {
            return Err(unsupported("blending with the minimum or maximum"));
        }

        let depth = desc.depth_stencil.as_ref();
        if depth.is_some_and(|depth| depth.bias.is_enabled()) {
            return Err(unsupported("a depth bias"));
        }
        let primitive = conv::map_primitive_state(&desc.primitive);
        let mask = target.map_or(wgt::ColorWrites::empty(), |target| target.write_mask);
        Ok(Self(Arc::new(Pipeline {
            program,
            attributes,
            stream,
            has_instance_data,
            topology,
            front_face: primitive.front_face,
            cull_face: (primitive.cull_face != 0).then_some(primitive.cull_face),
            depth: depth
                .map(|depth| {
                    (
                        conv::map_compare_func(depth.depth_compare.unwrap_or_default()),
                        depth.depth_write_enabled.unwrap_or_default(),
                    )
                })
                .filter(|&depth| depth != (glow::ALWAYS, false)),
            blend,
            // The channels are its lowest bits, in this order.
            color_mask: [0, 1, 2, 3].map(|channel| mask.bits() & 1 << channel != 0),
            has_refused: atomic::AtomicBool::new(false),
        })))
    }

    /// Deletes the program too, if no other pipeline uses it.
    pub(super) unsafe fn delete(self, shared: &Shared) {
        let mut programs = shared.programs.lock();
        let Some(pipeline) = Arc::into_inner(self.0) else {
            return log::error!("A pipeline is destroyed while commands use it");
        };
        if let Some(program) = Arc::into_inner(pipeline.program) {
            unsafe { shared.context.lock().delete_program(program.raw) };
            programs.retain(|_, program| program.strong_count() > 0);
        }
    }
}

fn write_shader(
    shared: &Shared,
    stage: ShaderStage,
    desc: &crate::ProgrammableStage<ShaderModule>,
    wide_attributes: &[usize],
    encodes: bool,
) -> Result<glsl::Shader, PipelineError> {
    let bit = match stage {
        ShaderStage::Vertex => wgt::ShaderStages::VERTEX,
        _ => wgt::ShaderStages::FRAGMENT,
    };
    let shader = &desc.module.0;
    let (module, info) = naga::back::pipeline_constants::process_overrides(
        &shader.module,
        &shader.info,
        Some((stage, desc.entry_point)),
        desc.constants,
    )
    .map_err(|error| PipelineError::PipelineConstants(bit, error.to_string()))?;
    let entry_point = module
        .entry_points
        .iter()
        .position(|entry| entry.stage == stage && entry.name == desc.entry_point)
        .ok_or(PipelineError::EntryPoint(stage))?;
    glsl::write(
        &module,
        &info,
        entry_point,
        wide_attributes,
        encodes,
        shared.uniform_vectors,
    )
    .map_err(|error| PipelineError::Linkage(bit, error))
}

/// Returns a program that another pipeline has already, or links a new one.
unsafe fn find_program(
    shared: &Shared,
    layout: &PipelineLayout,
    shaders: [glsl::Shader; 2],
    attributes: &[(u32, String)],
    cache: Option<&ProgramCache>,
) -> Result<Arc<Program>, PipelineError> {
    let mut bindings = Vec::new();
    let mut add_slot = |binding| {
        let Slot { group, index } = layout.slot(binding);
        bindings.extend([group, index]);
    };
    for shader in &shaders {
        for texture in &shader.textures {
            add_slot(texture.binding);
            texture.sampler.map(&mut add_slot);
        }
        for block in &shader.uniforms {
            add_slot(block.binding);
        }
    }
    let key = ProgramKey {
        vertex_shader: shaders[0].source.clone(),
        fragment_shader: shaders[1].source.clone(),
        layout: bindings,
    };

    let mut programs = shared.programs.lock();
    if let Some(program) = programs.get(&key).and_then(Weak::upgrade) {
        return Ok(program);
    }
    let gl = shared.context.lock();
    let program = unsafe { Program::new(&gl, layout, shaders, attributes, &shared.driver, cache) }
        .map_err(|error| PipelineError::Linkage(wgt::ShaderStages::VERTEX_FRAGMENT, error))?;
    let program = Arc::new(program);
    programs.insert(key, Arc::downgrade(&program));
    Ok(program)
}
