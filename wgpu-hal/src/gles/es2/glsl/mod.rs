//! Writes GLSL ES 1.00, which naga's own writer does not go down to.
//!
//! The language has no bit operations, no unsigned integers, no array values, and no integers
//! between shader stages. This is what stands in for them:
//!
//! - `u32` is an `int` with the same bits. Drivers may compute with floats, so only values up to
//!   2^24 are exact in vertex shaders, and up to 2^11 in fragment shaders. Larger constants fail,
//!   but nothing checks what buffers hold. Values from 2^31 on are negative, also to `<` and `>>`.
//! - Shifts and masks are divisions and remainders. The second operand has to be a constant.
//! - Vertex shaders can read the bits of a float from a `u32`. It keeps 16 bits of its fraction.
//! - Integers pass from vertex to fragment shaders as interpolated floats. All vertices of a
//!   primitive have to agree on them, and Mali-400 only keeps values up to 2048 apart.
//! - The size of a texture is a uniform, see [`Texture::size_name`].
//! - A uniform block is an array of `vec4`, see [`UniformBlock`].
//! - Matrices that are not square are structs of columns, for access to these only.
//!
//! More could be written this way, but no shader for these devices needs it. It fails with a message.

mod body;
#[cfg(test)]
mod tests;

use alloc::{borrow::ToOwned, format, string::String, string::ToString as _, vec, vec::Vec};
use core::fmt::{Display, Write as _};
use core::ops::Range;

use hashbrown::HashMap;
use naga::{
    valid::{FunctionInfo, ModuleInfo},
    AddressSpace, Binding, Block, BuiltIn, Constant, Expression, Function, GlobalVariable, Handle,
    ImageClass, ImageDimension, Literal, Module, ResourceBinding, Scalar, ScalarKind, ShaderStage,
    Statement, Type, TypeInner, VectorSize,
};

use self::body::Body;

/// Numbers the vertices. Attribute.
pub const VERTEX_INDEX: &str = "vertex_index";
/// Numbers the instances. Attribute.
pub const INSTANCE_INDEX: &str = "instance_index";

/// The attribute of a location. The second one has the third and the fourth 32-bit integer.
pub fn attribute_names(location: u32) -> [String; 2] {
    [format!("a{location}"), format!("a{location}b")]
}

/// How many `vec4` uniforms a stage can have on every device that the adapter accepts. Bevy's view
/// takes 49 of them, and one buffer gets 5/8 of what there is.
pub const MIN_UNIFORM_VECTORS: u32 = 80;

#[derive(Debug)]
pub struct Shader {
    pub source: String,
    pub uniforms: Vec<UniformBlock>,
    pub textures: Vec<Texture>,
}

/// A `vec4` array with the part of a uniform block that the shader reads. All of its values are
/// floats, so that a single GL call can set them.
#[derive(Debug)]
pub struct UniformBlock {
    pub binding: ResourceBinding,
    pub name: String,
    /// The first and the last vector, counted from the start of the block. Excludes the last one.
    pub vectors: Range<u32>,
    /// Which four bytes hold an integer, counted from the first vector.
    pub integers: Vec<u32>,
}

#[derive(Debug)]
pub struct Texture {
    pub name: String,
    pub binding: ResourceBinding,
    /// Missing if the shader only reads the size.
    pub sampler: Option<ResourceBinding>,
}

impl Texture {
    /// The uniform with the width and height, if the shader needs it.
    pub fn size_name(&self) -> String {
        format!("{}_size", self.name)
    }
}

type Result<T = ()> = core::result::Result<T, String>;

fn unsupported<T>(what: impl Display) -> Result<T> {
    Err(format!("GLSL ES 1.00 does not implement {what}"))
}

/// Writes an entry point and everything it uses. Fails with the reason if it needs more than ES
/// 1.00 with `GL_OES_standard_derivatives` and `uniform_vectors` offer.
///
/// `wide_attributes` counts the 32-bit integers in the vertex format of each location. These arrive
/// in halves, the lower one first. `encodes` tells whether the target holds sRGB.
pub fn write(
    module: &Module,
    info: &ModuleInfo,
    entry_point_index: usize,
    wide_attributes: &[usize],
    encodes: bool,
    uniform_vectors: u32,
) -> Result<Shader> {
    let entry_point = &module.entry_points[entry_point_index];
    let stage = entry_point.stage;
    if !matches!(stage, ShaderStage::Vertex | ShaderStage::Fragment) {
        return unsupported(format_args!("{stage:?} shaders"));
    }
    let entry_info = info.get_entry_point(entry_point_index);
    let mut writer = Writer {
        module,
        stage,
        wide_attributes,
        encodes,
        helpers: Vec::new(),
        textures: Vec::new(),
        uniforms: HashMap::new(),
        names: 0,
    };

    let mut functions = String::new();
    let mut used = vec![false; module.functions.len()];
    mark_calls(module, &entry_point.function.body, &mut used);
    for (handle, function) in module.functions.iter() {
        if used[handle.index()] {
            functions += &writer.function(handle, function, &info[handle])?;
        }
    }
    let (interface, main) = writer.entry_point(&entry_point.function, entry_info)?;

    let mut source = writer.header();
    for (_, ty) in module.types.iter() {
        if let TypeInner::Matrix { columns, rows, .. } = ty.inner {
            if columns != rows {
                let columns: String = (0..columns as u32)
                    .map(|c| format!("vec{} c{c}; ", rows as u32))
                    .collect();
                writeln!(source, "struct {} {{ {columns}}};", type_name(&ty.inner)?).unwrap();
            }
        }
    }
    for (handle, ty) in module.types.iter() {
        if let TypeInner::Struct { ref members, .. } = ty.inner {
            // Structs that cannot be written fail where they are used.
            if let Ok(members) = writer.struct_members(members) {
                writeln!(source, "struct S{} {{ {members}}};", handle.index()).unwrap();
            }
        }
    }
    source += &interface;

    let mut uniforms = Vec::new();
    let mut vector_count = 0;
    for (handle, variable) in module.global_variables.iter() {
        if entry_info[handle].is_empty() {
            continue;
        }
        let name = writer.global_name(handle);
        match variable.space {
            AddressSpace::Uniform => {
                let Some(vectors) = writer.uniforms.get(&handle).cloned() else {
                    continue;
                };
                writeln!(source, "#define {name}_(i) (i - {})", vectors.start).unwrap();
                writeln!(source, "uniform vec4 {name}[{}];", vectors.len()).unwrap();
                vector_count += vectors.len();
                let mut integers = Vec::new();
                writer.integers(variable.ty, 0, &mut integers);
                let words = vectors.start * 4..vectors.end * 4;
                integers.retain(|word| words.contains(word));
                integers.iter_mut().for_each(|word| *word -= words.start);
                uniforms.push(UniformBlock {
                    binding: variable.binding.expect("uniform buffers have a binding"),
                    name,
                    vectors,
                    integers,
                });
            }
            AddressSpace::Handle => {}
            space => return unsupported(format_args!("the address space {space:?}")),
        }
    }

    let mut textures = Vec::new();
    for &handle in &writer.textures {
        let mut samplers = entry_info.sampling_set.iter().filter(|k| k.image == handle);
        let sampler = samplers.next().map(|key| key.sampler);
        if samplers.next().is_some() {
            return unsupported("several samplers for one texture");
        }
        let binding =
            |variable: Handle<GlobalVariable>| module.global_variables[variable].binding.unwrap();
        let texture = Texture {
            name: writer.global_name(handle),
            binding: binding(handle),
            sampler: sampler.map(binding),
        };
        writeln!(source, "uniform sampler2D {};", texture.name).unwrap();
        let size = texture.size_name();
        if functions.contains(&size) || main.contains(&size) {
            writeln!(source, "uniform vec2 {size};").unwrap();
            vector_count += 1;
        }
        textures.push(texture);
    }
    if vector_count > uniform_vectors as usize {
        return Err(format!(
            "the uniforms take {vector_count} vectors, but this device has {uniform_vectors}"
        ));
    }

    for helper in &writer.helpers {
        writeln!(source, "{helper}").unwrap();
    }
    source += &functions;
    source += &main;
    Ok(Shader {
        source,
        uniforms,
        textures,
    })
}

fn mark_calls(module: &Module, block: &Block, used: &mut [bool]) {
    visit(block, &mut |statement| {
        if let Statement::Call { function, .. } = *statement {
            if !core::mem::replace(&mut used[function.index()], true) {
                mark_calls(module, &module.functions[function].body, used);
            }
        }
    });
}

/// Calls `visitor` for all statements, also nested ones.
fn visit<'a>(block: &'a Block, visitor: &mut impl FnMut(&'a Statement)) {
    for statement in block.iter() {
        visitor(statement);
        match *statement {
            Statement::Block(ref block) => visit(block, visitor),
            Statement::If {
                ref accept,
                ref reject,
                ..
            } => {
                visit(accept, visitor);
                visit(reject, visitor);
            }
            Statement::Switch { ref cases, .. } => {
                for case in cases {
                    visit(&case.body, visitor);
                }
            }
            Statement::Loop {
                ref body,
                ref continuing,
                ..
            } => {
                visit(body, visitor);
                visit(continuing, visitor);
            }
            _ => {}
        }
    }
}

struct Writer<'a> {
    module: &'a Module,
    stage: ShaderStage,
    wide_attributes: &'a [usize],
    encodes: bool,
    /// Functions that stand in for operators and built-ins, each after the ones it calls.
    helpers: Vec<String>,
    /// In the order of their first use.
    textures: Vec<Handle<GlobalVariable>>,
    /// The vectors that the shader reads from each uniform block.
    uniforms: HashMap<Handle<GlobalVariable>, Range<u32>>,
    /// Counts the names of helper variables.
    names: u32,
}

impl<'a> Writer<'a> {
    fn header(&self) -> String {
        let mut out = "#version 100\n".to_owned();
        if self.stage == ShaderStage::Fragment {
            out += "#extension GL_OES_standard_derivatives : require\n";
            // Fragment shaders only have to support mediump floats, and Mali-400 stops there.
            out += "precision mediump float;\n";
        }
        out + "precision highp int;\n"
    }

    fn helper(&mut self, definition: String) {
        if !self.helpers.contains(&definition) {
            self.helpers.push(definition);
        }
    }

    /// How many bits of an integer survive if the driver computes with floats.
    fn integer_bits(&self) -> u32 {
        match self.stage {
            ShaderStage::Vertex => 24,
            _ => 11,
        }
    }

    fn integer(&self, value: i32) -> Result<String> {
        match value {
            _ if value.unsigned_abs() > 1 << self.integer_bits() => {
                unsupported(format_args!("the integer {value} in this stage"))
            }
            0.. => Ok(value.to_string()),
            _ => Ok(format!("({value})")),
        }
    }

    fn literal(&self, literal: Literal) -> Result<String> {
        match literal {
            Literal::F32(value) if value.is_finite() => Ok(match value.is_sign_negative() {
                true => format!("({value:?})"),
                false => format!("{value:?}"),
            }),
            Literal::U32(value) => self.integer(value as i32),
            Literal::I32(value) => self.integer(value),
            Literal::Bool(value) => Ok(value.to_string()),
            _ => unsupported(format_args!("the literal {literal:?}")),
        }
    }

    fn new_name(&mut self, prefix: &str) -> String {
        self.names += 1;
        format!("{prefix}{}", self.names)
    }

    /// Both stages have their own uniforms, because the precision of shared ones has to match.
    fn global_name(&self, handle: Handle<GlobalVariable>) -> String {
        let stage = match self.stage {
            ShaderStage::Vertex => 'v',
            _ => 'f',
        };
        format!("g{}{stage}", handle.index())
    }

    fn type_name(&self, ty: Handle<Type>) -> Result<String> {
        match self.module.types[ty].inner {
            TypeInner::Struct { ref members, .. } => {
                self.struct_members(members)?;
                Ok(format!("S{}", ty.index()))
            }
            ref inner => type_name(inner),
        }
    }

    fn struct_members(&self, members: &[naga::StructMember]) -> Result<String> {
        let mut out = String::new();
        for (index, member) in members.iter().enumerate() {
            let declaration = self.declaration(member.ty, &format!("m{index}"))?;
            write!(out, "{declaration}; ").unwrap();
        }
        Ok(out)
    }

    /// The element type and length of an array.
    fn array(&self, ty: Handle<Type>) -> Option<(Handle<Type>, u32)> {
        match self.module.types[ty].inner {
            TypeInner::Array {
                base,
                size: naga::ArraySize::Constant(count),
                ..
            } => Some((base, count.get())),
            _ => None,
        }
    }

    fn declaration(&self, ty: Handle<Type>, name: &str) -> Result<String> {
        match self.array(ty) {
            Some((base, _)) if self.array(base).is_some() => unsupported("arrays of arrays"),
            Some((base, count)) => Ok(format!("{} {name}[{count}]", self.type_name(base)?)),
            None => Ok(format!("{} {name}", self.type_name(ty)?)),
        }
    }

    /// Finds the integers in a uniform block. Counts in steps of four bytes.
    fn integers(&self, ty: Handle<Type>, start: u32, out: &mut Vec<u32>) {
        match self.module.types[ty].inner {
            TypeInner::Array { base, stride, .. } => {
                let (_, count) = self.array(ty).expect("uniform arrays have a size");
                for index in 0..count {
                    self.integers(base, start + index * stride / 4, out);
                }
            }
            TypeInner::Struct { ref members, .. } => {
                for member in members {
                    self.integers(member.ty, start + member.offset / 4, out);
                }
            }
            ref inner if inner.scalar_kind() != Some(ScalarKind::Float) => {
                out.extend(start..start + inner.size(self.module.to_ctx()) / 4);
            }
            _ => {}
        }
    }

    /// Reads a value from a uniform block.
    fn uniform(&mut self, name: &str, ty: &TypeInner, place: &UniformPlace) -> Result<String> {
        let at = |offset| UniformPlace {
            offset: place.offset + offset,
            ..place.clone()
        };
        let mut parts = Vec::new();
        match *ty {
            TypeInner::Scalar(_) | TypeInner::Vector { .. } => {
                let first = place.offset / 16;
                let end = (place.offset + place.reach + ty.size(self.module.to_ctx())).div_ceil(16);
                let used = self.uniforms.entry(place.variable).or_insert(first..end);
                *used = used.start.min(first)..used.end.max(end);

                let block = self.global_name(place.variable);
                let vector = format!("{block}[{}{block}_({first})]", place.index);
                let count = match *ty {
                    TypeInner::Vector { size, .. } => size as usize,
                    _ => 1,
                };
                let component = place.offset as usize % 16 / 4;
                let components = &"xyzw"[component..component + count];
                return Ok(match ty.scalar_kind() {
                    Some(ScalarKind::Float) if count == 4 => vector,
                    Some(ScalarKind::Float) => format!("{vector}.{components}"),
                    _ => format!("{name}({vector}.{components})"),
                });
            }
            TypeInner::Matrix {
                columns,
                rows,
                scalar,
            } => {
                let column = TypeInner::Vector { size: rows, scalar };
                for index in 0..columns as u32 {
                    parts.push(self.uniform("", &column, &at(index * column_stride(rows)))?);
                }
            }
            TypeInner::Struct { ref members, .. } => {
                for member in members {
                    let name = self.type_name(member.ty)?;
                    let module = self.module;
                    let ty = &module.types[member.ty].inner;
                    parts.push(self.uniform(&name, ty, &at(member.offset))?);
                }
            }
            _ => return unsupported("copies of arrays in uniform buffers"),
        }
        Ok(format!("{name}({})", parts.join(", ")))
    }

    fn zero(&self, ty: Handle<Type>) -> Result<String> {
        let name = self.type_name(ty)?;
        Ok(match self.module.types[ty].inner {
            TypeInner::Struct { ref members, .. } => {
                let zeros: Result<Vec<_>> = members.iter().map(|m| self.zero(m.ty)).collect();
                format!("{name}({})", zeros?.join(", "))
            }
            ref inner => zero(inner)?,
        })
    }

    fn constant(&self, handle: Handle<Constant>) -> Result<String> {
        self.constant_expression(self.module.constants[handle].init)
    }

    fn constant_expression(&self, handle: Handle<Expression>) -> Result<String> {
        match self.module.global_expressions[handle] {
            Expression::Literal(value) => self.literal(value),
            Expression::Constant(constant) => self.constant(constant),
            Expression::ZeroValue(ty) => self.zero(ty),
            Expression::Compose { ty, ref components } => {
                let values: Result<Vec<_>> = components
                    .iter()
                    .map(|&component| self.constant_expression(component))
                    .collect();
                Ok(format!("{}({})", self.type_name(ty)?, values?.join(", ")))
            }
            Expression::Splat { size, value } => {
                let value = self.constant_expression(value)?;
                let prefix = match value.as_bytes() {
                    [b't' | b'f', ..] => "b",
                    _ if value.contains(['.', 'e']) => "",
                    _ => "i",
                };
                Ok(format!("{prefix}vec{}({value})", size as u32))
            }
            ref other => unsupported(format_args!("the constant expression {other:?}")),
        }
    }

    fn function(
        &mut self,
        handle: Handle<Function>,
        function: &'a Function,
        info: &'a FunctionInfo,
    ) -> Result<String> {
        let result = match function.result {
            Some(ref result) => self.type_name(result.ty)?,
            None => "void".to_owned(),
        };
        let mut arguments = Vec::new();
        for (index, argument) in function.arguments.iter().enumerate() {
            let name = format!("p{index}");
            arguments.push(match self.module.types[argument.ty].inner {
                TypeInner::Sampler { .. } => continue,
                _ => self.declaration(argument.ty, &name)?,
            });
        }
        let body = Body::new(self, function, info, false).write()?;
        Ok(format!(
            "{result} f{}({}) {{\n{body}}}\n",
            handle.index(),
            arguments.join(", ")
        ))
    }

    /// Returns the declarations of the attributes or varyings, and the function.
    fn entry_point(
        &mut self,
        function: &'a Function,
        info: &'a FunctionInfo,
    ) -> Result<(String, String)> {
        let mut interface = String::new();
        let mut main = "void main() {\n".to_owned();
        for (index, argument) in function.arguments.iter().enumerate() {
            let value = match self.module.types[argument.ty].inner {
                TypeInner::Struct { ref members, .. } if argument.binding.is_none() => {
                    let mut values = Vec::new();
                    for member in members {
                        values.push(self.input(member.ty, &member.binding, &mut interface)?);
                    }
                    format!("{}({})", self.type_name(argument.ty)?, values.join(", "))
                }
                _ => self.input(argument.ty, &argument.binding, &mut interface)?,
            };
            let name = self.type_name(argument.ty)?;
            writeln!(main, "{name} p{index} = {value};").unwrap();
        }
        if self.stage == ShaderStage::Vertex {
            if let Some(ref result) = function.result {
                self.for_each_output(result, |writer, location, _, ty, _| {
                    if let Some(location) = location {
                        let ty = float_type(&writer.module.types[ty].inner)?;
                        writeln!(interface, "varying {ty} v{location};").unwrap();
                    }
                    Ok(())
                })?;
            }
        }
        main += &Body::new(self, function, info, true).write()?;
        Ok((interface, main + "}\n"))
    }

    /// Declares an input of the entry point and returns its value.
    fn input(
        &mut self,
        ty: Handle<Type>,
        binding: &Option<Binding>,
        interface: &mut String,
    ) -> Result<String> {
        let inner = &self.module.types[ty].inner;
        let binding = binding.as_ref().expect("inputs have a binding");
        Ok(match (self.stage, binding) {
            (ShaderStage::Vertex, Binding::BuiltIn(BuiltIn::VertexIndex)) => {
                writeln!(interface, "attribute float {VERTEX_INDEX};").unwrap();
                format!("int({VERTEX_INDEX})")
            }
            (ShaderStage::Vertex, Binding::BuiltIn(BuiltIn::InstanceIndex)) => {
                writeln!(interface, "attribute float {INSTANCE_INDEX};").unwrap();
                format!("int({INSTANCE_INDEX})")
            }
            (ShaderStage::Vertex, &Binding::Location { location, .. }) => {
                let names @ [name, _] = &attribute_names(location);
                let is_integer = inner.scalar_kind() != Some(ScalarKind::Float);
                let wide = self.wide_attributes.get(location as usize);
                if let Some(&wide @ 1..) = wide.filter(|_| is_integer) {
                    self.helper(
                        "int w_join(vec2 h) { return int(h.x) \
                         + int(h.y < 32768.0 ? h.y : h.y - 65536.0) * 65536; }"
                            .to_owned(),
                    );
                    let count = match *inner {
                        TypeInner::Vector { size, .. } => size as usize,
                        _ => 1,
                    };
                    if count > wide {
                        return unsupported("integers that the vertex format does not have");
                    }
                    for name in &names[..count.div_ceil(2)] {
                        writeln!(interface, "attribute vec4 {name};").unwrap();
                    }
                    let values: Vec<_> = (0..count)
                        .map(|i| format!("w_join({}.{})", names[i / 2], ["xy", "zw"][i % 2]))
                        .collect();
                    return Ok(format!("{}({})", type_name(inner)?, values.join(", ")));
                }
                writeln!(interface, "attribute {} {name};", float_type(inner)?).unwrap();
                match is_integer {
                    true => format!("{}({name})", type_name(inner)?),
                    false => name.clone(),
                }
            }
            (ShaderStage::Fragment, Binding::BuiltIn(BuiltIn::Position { .. })) => {
                "gl_FragCoord".to_owned()
            }
            (
                ShaderStage::Fragment,
                &Binding::Location {
                    location,
                    interpolation,
                    ..
                },
            ) => {
                if interpolation == Some(naga::Interpolation::Linear) {
                    return unsupported("linear interpolation");
                }
                writeln!(interface, "varying {} v{location};", float_type(inner)?).unwrap();
                from_float(&format!("v{location}"), inner)?
            }
            _ => return unsupported(format_args!("the input {binding:?}")),
        })
    }

    /// Calls `write` with the location or the built-in, the type and the member of each output.
    fn for_each_output(
        &self,
        result: &naga::FunctionResult,
        mut write: impl FnMut(
            &Self,
            Option<u32>,
            Option<BuiltIn>,
            Handle<Type>,
            Option<usize>,
        ) -> Result,
    ) -> Result {
        let mut output = |binding: &Option<Binding>, ty, member| match *binding {
            Some(Binding::Location { location, .. }) => {
                write(self, Some(location), None, ty, member)
            }
            Some(Binding::BuiltIn(built_in)) => write(self, None, Some(built_in), ty, member),
            None => unsupported("outputs without a binding"),
        };
        match self.module.types[result.ty].inner {
            TypeInner::Struct { ref members, .. } if result.binding.is_none() => {
                for (index, member) in members.iter().enumerate() {
                    output(&member.binding, member.ty, Some(index))?;
                }
                Ok(())
            }
            _ => output(&result.binding, result.ty, None),
        }
    }
}

/// Where a uniform block has a value. An array element can depend on a variable.
#[derive(Clone)]
struct UniformPlace {
    variable: Handle<GlobalVariable>,
    /// In bytes, with the first element of these arrays.
    offset: u32,
    /// Which vector after that one it is: a sum in GLSL that ends in `+`, or nothing.
    index: String,
    /// How many bytes behind `offset` it can be.
    reach: u32,
}

fn is_oblong(ty: &TypeInner) -> bool {
    matches!(*ty, TypeInner::Matrix { columns, rows, .. } if columns != rows)
}

fn column_stride(rows: VectorSize) -> u32 {
    4 * (rows as u32).next_power_of_two()
}

fn type_name(ty: &TypeInner) -> Result<String> {
    let kind = |scalar: Scalar| match (scalar.kind, scalar.width) {
        (ScalarKind::Float, 4) => Ok(("float", "")),
        (ScalarKind::Sint | ScalarKind::Uint, 4) => Ok(("int", "i")),
        (ScalarKind::Bool, _) => Ok(("bool", "b")),
        _ => unsupported(format_args!("the type {scalar:?}")),
    };
    Ok(match *ty {
        TypeInner::Scalar(scalar) => kind(scalar)?.0.to_owned(),
        TypeInner::Vector { size, scalar } => format!("{}vec{}", kind(scalar)?.1, size as u32),
        TypeInner::Matrix {
            columns,
            rows,
            scalar: Scalar::F32,
        } => match (columns as u32, rows as u32) {
            (columns, rows) if columns == rows => format!("mat{columns}"),
            (columns, rows) => format!("Mat{columns}x{rows}"),
        },
        TypeInner::Image {
            dim: ImageDimension::D2,
            arrayed: false,
            class:
                ImageClass::Sampled {
                    kind: ScalarKind::Float | ScalarKind::Uint,
                    multi: false,
                },
        } => "sampler2D".to_owned(),
        _ => return unsupported(format_args!("the type {ty:?}")),
    })
}

/// The float type with as many components as `ty`.
fn float_type(ty: &TypeInner) -> Result<String> {
    Ok(match *ty {
        TypeInner::Scalar(_) => "float".to_owned(),
        TypeInner::Vector { size, .. } => format!("vec{}", size as u32),
        _ => return unsupported(format_args!("the interface type {ty:?}")),
    })
}

/// Rounds an integer that was passed on as a float.
fn from_float(value: &str, ty: &TypeInner) -> Result<String> {
    Ok(match ty.scalar_kind() {
        Some(ScalarKind::Float) => value.to_owned(),
        _ => format!("{}(floor({value} + 0.5))", type_name(ty)?),
    })
}

fn zero(ty: &TypeInner) -> Result<String> {
    let zero = match ty.scalar_kind() {
        Some(ScalarKind::Bool) => "false",
        Some(ScalarKind::Float) => "0.0",
        _ => "0",
    };
    Ok(match *ty {
        TypeInner::Scalar(_) => zero.to_owned(),
        _ => format!("{}({zero})", type_name(ty)?),
    })
}
