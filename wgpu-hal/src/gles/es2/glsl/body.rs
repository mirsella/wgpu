//! Writes the statements and expressions of a function.

use alloc::{borrow::ToOwned, format, string::String, vec, vec::Vec};
use core::fmt::Write as _;

use hashbrown::HashMap;
use naga::{
    valid::FunctionInfo, AddressSpace, BinaryOperator as Bo, Block, BuiltIn, Expression, Function,
    Handle, Literal, ScalarKind, ShaderStage, Statement, SwitchCase, SwitchValue, SwizzleComponent,
    Type, TypeInner,
};

use super::{
    column_stride, float_type, is_oblong, type_name, unsupported, visit, Result, UniformPlace,
    Writer,
};

pub(super) struct Body<'a, 'w> {
    writer: &'w mut Writer<'a>,
    function: &'a Function,
    info: &'a FunctionInfo,
    is_entry_point: bool,
    /// Expressions that were assigned to a variable.
    names: HashMap<Handle<Expression>, String>,
    /// Whether a `break` would end a `switch`, which the output does not have.
    in_switch: bool,
    out: String,
}

impl<'a, 'w> Body<'a, 'w> {
    pub(super) fn new(
        writer: &'w mut Writer<'a>,
        function: &'a Function,
        info: &'a FunctionInfo,
        is_entry_point: bool,
    ) -> Self {
        Self {
            writer,
            function,
            info,
            is_entry_point,
            names: HashMap::new(),
            in_switch: false,
            out: String::new(),
        }
    }

    pub(super) fn write(mut self) -> Result<String> {
        for (handle, variable) in self.function.local_variables.iter() {
            let name = format!("l{}", handle.index());
            if let Some((base, count)) = self.writer.array(variable.ty) {
                let elements = match variable.init.map(|init| &self.function.expressions[init]) {
                    Some(Expression::Compose { components, .. }) => components
                        .iter()
                        .map(|&component| self.expression(component))
                        .collect::<Result<_>>()?,
                    None | Some(Expression::ZeroValue(_)) => {
                        vec![self.writer.zero(base)?; count as usize]
                    }
                    Some(other) => return unsupported(format_args!("the array {other:?}")),
                };
                self.declare_array(variable.ty, &name, elements)?;
                continue;
            }
            let value = match variable.init {
                Some(init) => self.expression(init)?,
                None => self.writer.zero(variable.ty)?,
            };
            let ty = self.writer.type_name(variable.ty)?;
            writeln!(self.out, "{ty} {name} = {value};").unwrap();
        }

        self.block(&self.function.body)?;
        Ok(self.out)
    }

    fn declare_array(&mut self, ty: Handle<Type>, name: &str, elements: Vec<String>) -> Result {
        let declaration = self.writer.declaration(ty, name)?;
        writeln!(self.out, "{declaration};").unwrap();
        for (index, element) in elements.iter().enumerate() {
            writeln!(self.out, "{name}[{index}] = {element};").unwrap();
        }
        Ok(())
    }

    /// The type of a value, or of what a pointer points to.
    fn ty(&self, handle: Handle<Expression>) -> TypeInner {
        let types = &self.writer.module.types;
        match *self.info[handle].ty.inner_with(types) {
            TypeInner::Pointer { base, .. } => types[base].inner.clone(),
            TypeInner::ValuePointer {
                size: Some(size),
                scalar,
                ..
            } => TypeInner::Vector { size, scalar },
            TypeInner::ValuePointer {
                size: None, scalar, ..
            } => TypeInner::Scalar(scalar),
            ref inner => inner.clone(),
        }
    }

    fn is_pointer(&self, handle: Handle<Expression>) -> bool {
        let ty = self.info[handle].ty.inner_with(&self.writer.module.types);
        ty.pointer_space().is_some()
    }

    fn kind(&self, handle: Handle<Expression>) -> Option<ScalarKind> {
        self.ty(handle).scalar_kind()
    }

    fn type_name(&self, handle: Handle<Expression>) -> Result<String> {
        match self.info[handle].ty {
            naga::proc::TypeResolution::Handle(ty) => self.writer.type_name(ty),
            naga::proc::TypeResolution::Value(ref inner) => type_name(inner),
        }
    }

    fn array_type(&self, handle: Handle<Expression>) -> Option<Handle<Type>> {
        let ty = self.info[handle].ty.handle()?;
        self.writer.array(ty).map(|_| ty)
    }

    fn block(&mut self, block: &'a [Statement]) -> Result {
        for statement in block.iter() {
            self.statement(statement)?;
        }
        Ok(())
    }

    fn statement(&mut self, statement: &'a Statement) -> Result {
        match *statement {
            Statement::Emit(ref range) => {
                for handle in range.clone() {
                    self.emit(handle)?;
                }
            }
            Statement::Block(ref block) => {
                self.out += "{\n";
                self.block(block)?;
                self.out += "}\n";
            }
            Statement::If {
                condition,
                ref accept,
                ref reject,
            } => {
                let condition = self.expression(condition)?;
                writeln!(self.out, "if ({condition}) {{").unwrap();
                self.block(accept)?;
                if !reject.is_empty() {
                    self.out += "} else {\n";
                    self.block(reject)?;
                }
                self.out += "}\n";
            }
            Statement::Loop {
                ref body,
                ref continuing,
                break_if: None,
            } => self.repeat(body, continuing)?,
            Statement::Switch {
                selector,
                ref cases,
            } => self.switch(selector, cases)?,
            Statement::Break if self.in_switch => return unsupported("`break` inside a case"),
            Statement::Break => self.out += "break;\n",
            Statement::Kill => self.out += "discard;\n",
            Statement::Return { value } => self.returns(value)?,
            Statement::Store { pointer, value } => {
                let target = self.expression(pointer)?;
                let source = self.expression(value)?;
                if self.array_type(value).is_some() {
                    return unsupported("copies of arrays");
                }
                writeln!(self.out, "{target} = {source};").unwrap();
            }
            Statement::Call {
                function,
                ref arguments,
                result,
            } => {
                let mut values = Vec::new();
                for &argument in arguments {
                    if !matches!(self.ty(argument), TypeInner::Sampler { .. }) {
                        values.push(self.expression(argument)?);
                    }
                }
                let call = format!("f{}({})", function.index(), values.join(", "));
                match result {
                    Some(result) => self.assign(result, &call)?,
                    None => writeln!(self.out, "{call};").unwrap(),
                }
            }
            Statement::Continue => return unsupported("continue"),
            ref other => return unsupported(format_args!("the statement {other:?}")),
        }
        Ok(())
    }

    fn assign(&mut self, handle: Handle<Expression>, value: &str) -> Result {
        let name = format!("e{}", handle.index());
        let ty = self.type_name(handle)?;
        writeln!(self.out, "{ty} {name} = {value};").unwrap();
        self.names.insert(handle, name);
        Ok(())
    }

    /// Evaluates an expression now if it is needed later and its value could change, or if several
    /// others need it.
    fn emit(&mut self, handle: Handle<Expression>) -> Result {
        let expression = &self.function.expressions[handle];
        let uses = self.info[handle].ref_count;
        if self.is_pointer(handle) || uses == 0 {
            return Ok(());
        }
        if let Some(ty) = self.array_type(handle) {
            let Expression::Compose { ref components, .. } = *expression else {
                return unsupported("copies of arrays");
            };
            let name = format!("e{}", handle.index());
            let elements: Result<Vec<_>> = components.iter().map(|&c| self.expression(c)).collect();
            self.declare_array(ty, &name, elements?)?;
            self.names.insert(handle, name);
            return Ok(());
        }
        if uses >= expression.bake_ref_count() && !self.is_plain_uniform(handle)? {
            let value = self.expression(handle)?;
            self.assign(handle, &value)?;
        }
        Ok(())
    }

    /// Whether this reads numbers at a fixed place in a uniform block. They stay the same, and a
    /// variable takes up a register, which the Mali-400's compiler is slow to share out.
    fn is_plain_uniform(&mut self, handle: Handle<Expression>) -> Result<bool> {
        let Expression::Load { pointer } = self.function.expressions[handle] else {
            return Ok(false);
        };
        let ty = self.ty(handle);
        let is_float = ty.scalar_kind() == Some(ScalarKind::Float);
        let is_vector = is_float && !matches!(ty, TypeInner::Matrix { .. });
        let place = self.uniform_place(pointer)?;
        Ok(is_vector && place.is_some_and(|place| place.index.is_empty()))
    }

    fn repeat(&mut self, body: &'a Block, continuing: &'a Block) -> Result {
        match self.turns(body, continuing) {
            Some(turns) => {
                let i = self.writer.new_name("i");
                writeln!(self.out, "for (int {i} = 0; {i} < {turns}; {i}++) {{").unwrap();
            }
            None => self.out += "while (true) {\n",
        }
        let outer = core::mem::take(&mut self.in_switch);
        self.block(body)?;
        self.block(continuing)?;
        self.in_switch = outer;
        self.out += "}\n";
        Ok(())
    }

    /// Writes the cases as a chain of `if`, with the default last.
    fn switch(&mut self, selector: Handle<Expression>, cases: &'a [SwitchCase]) -> Result {
        let value = self.expression(selector)?;
        let name = self.writer.new_name("s");
        writeln!(self.out, "int {name} = {value};").unwrap();
        let outer = core::mem::replace(&mut self.in_switch, true);
        let mut conditions = Vec::new();
        let mut is_default = false;
        let mut default: &[Statement] = &[];
        let mut start = "if";
        for case in cases {
            match case.value {
                SwitchValue::I32(value) => conditions.push(self.writer.integer(value)?),
                SwitchValue::U32(value) => conditions.push(self.writer.integer(value as i32)?),
                SwitchValue::Default => is_default = true,
            }
            // A last `break` only ends the case.
            let body = match case.body[..] {
                [ref rest @ .., Statement::Break] => rest,
                ref body => body,
            };
            if case.fall_through {
                if !body.is_empty() {
                    return unsupported("cases that fall through");
                }
                continue;
            }
            if is_default {
                default = body;
            } else {
                let values = conditions.join(&format!(" || {name} == "));
                writeln!(self.out, "{start} ({name} == {values}) {{").unwrap();
                self.block(body)?;
                start = "} else if";
            }
            conditions.clear();
            is_default = false;
        }
        self.out += if start == "if" { "{\n" } else { "} else {\n" };
        self.block(default)?;
        self.out += "}\n";
        self.in_switch = outer;
        Ok(())
    }

    /// The most turns of a loop that counts up to a constant. Drivers only have to support those.
    fn turns(&self, body: &Block, continuing: &Block) -> Option<u32> {
        let expressions = &self.function.expressions;
        let variable = |pointer: Handle<Expression>| match expressions[pointer] {
            Expression::LocalVariable(variable) => Some(variable),
            _ => None,
        };
        let loaded = |value: Handle<Expression>| match expressions[value] {
            Expression::Load { pointer } => variable(pointer),
            _ => None,
        };

        let check = body.iter().find(|s| !matches!(s, Statement::Emit(_)))?;
        let Statement::If {
            condition,
            ref accept,
            ref reject,
        } = *check
        else {
            return None;
        };
        if !accept.is_empty() || !matches!(reject[..], [Statement::Break]) {
            return None;
        }
        let Expression::Binary { op, left, right } = expressions[condition] else {
            return None;
        };
        let counter = loaded(left)?;
        let end = match op {
            Bo::Less => self.constant_integer(right)?,
            Bo::LessEqual => self.constant_integer(right)? + 1,
            _ => return None,
        };

        let next = continuing.iter().find_map(|statement| match *statement {
            Statement::Store { pointer, value } if variable(pointer) == Some(counter) => {
                Some(value)
            }
            _ => None,
        })?;
        let step = match expressions[next] {
            Expression::Binary {
                op: Bo::Add,
                left,
                right,
            } if loaded(left) == Some(counter) => self.constant_integer(right)?,
            _ => return None,
        };

        // The loop itself may only take the step, and every other place has to start at a constant.
        let mut start = match self.function.local_variables[counter].init {
            Some(init) => self.constant_integer(init)?,
            None => 0,
        };
        let mut steps = 0;
        let mut count = |statement: &Statement| match *statement {
            Statement::Store { pointer, .. } => {
                steps += usize::from(variable(pointer) == Some(counter));
            }
            _ => {}
        };
        visit(body, &mut count);
        visit(continuing, &mut count);
        let mut is_known = step > 0 && steps == 1;
        visit(&self.function.body, &mut |statement| match *statement {
            Statement::Store { pointer, value } if variable(pointer) == Some(counter) => {
                match self.constant_integer(value) {
                    Some(value) => start = start.min(value),
                    None => is_known &= value == next,
                }
            }
            _ => {}
        });
        let turns = u32::try_from((end - start).max(0)).ok()?;
        is_known.then(|| turns.div_ceil(step as u32))
    }

    fn returns(&mut self, value: Option<Handle<Expression>>) -> Result {
        let Some(value) = value else {
            self.out += "return;\n";
            return Ok(());
        };
        let source = self.expression(value)?;
        if !self.is_entry_point {
            writeln!(self.out, "return {source};").unwrap();
            return Ok(());
        }
        let result = self.function.result.as_ref().expect("there is a result");
        let source = match self.function.expressions[value] {
            _ if self.names.contains_key(&value) || result.binding.is_some() => source,
            _ => {
                let name = self.writer.new_name("r");
                let ty = self.writer.type_name(result.ty)?;
                writeln!(self.out, "{ty} {name} = {source};").unwrap();
                name
            }
        };
        if self.writer.encodes {
            self.writer.helper(
                "vec4 w_encode(vec4 c) { vec3 v = clamp(c.rgb, 0.0, 1.0); \
                 return vec4(mix(1.055 * pow(v, vec3(1.0 / 2.4)) - 0.055, 12.92 * v, \
                 vec3(lessThan(v, vec3(0.0031308)))), c.a); }"
                    .to_owned(),
            );
        }
        let mut out = String::new();
        self.writer
            .for_each_output(result, |writer, location, built_in, ty, member| {
                let inner = &writer.module.types[ty].inner;
                let value = match member {
                    Some(member) => format!("{source}.m{member}"),
                    None => source.clone(),
                };
                match (writer.stage, location, built_in) {
                    (ShaderStage::Vertex, Some(location), _) => {
                        writeln!(out, "v{location} = {}({value});", float_type(inner)?).unwrap();
                    }
                    (ShaderStage::Vertex, _, Some(BuiltIn::Position { .. })) => {
                        // Like naga, for WebGPU's depth range and a target that is upside down.
                        writeln!(out, "gl_Position = {value};").unwrap();
                        out += "gl_Position.yz = vec2(-gl_Position.y, \
                                gl_Position.z * 2.0 - gl_Position.w);\n";
                    }
                    (ShaderStage::Fragment, Some(0), _) if type_name(inner)? == "vec4" => {
                        let encode = if writer.encodes { "w_encode" } else { "" };
                        writeln!(out, "gl_FragColor = {encode}({value});").unwrap();
                    }
                    _ => return unsupported("outputs other than one color with four floats"),
                }
                Ok(())
            })?;
        self.out += &out;
        self.out += "return;\n";
        Ok(())
    }

    fn constant_integer(&self, handle: Handle<Expression>) -> Option<i64> {
        fn literal(literal: Literal) -> Option<i64> {
            match literal {
                Literal::U32(value) => Some(value.into()),
                Literal::I32(value) => Some(value.into()),
                _ => None,
            }
        }
        match self.function.expressions[handle] {
            Expression::Literal(value) => literal(value),
            Expression::Constant(constant) => {
                let init = self.writer.module.constants[constant].init;
                match self.writer.module.global_expressions[init] {
                    Expression::Literal(value) => literal(value),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn expression(&mut self, handle: Handle<Expression>) -> Result<String> {
        if let Some(name) = self.names.get(&handle) {
            return Ok(name.clone());
        }
        Ok(match self.function.expressions[handle] {
            Expression::Literal(value) => self.writer.literal(value)?,
            Expression::Constant(constant) => self.writer.constant(constant)?,
            Expression::ZeroValue(ty) => self.writer.zero(ty)?,
            Expression::Compose { ty, ref components } => {
                let values: Result<Vec<_>> =
                    components.iter().map(|&c| self.expression(c)).collect();
                format!("{}({})", self.writer.type_name(ty)?, values?.join(", "))
            }
            Expression::Splat { value, .. } => {
                format!("{}({})", self.type_name(handle)?, self.expression(value)?)
            }
            Expression::Swizzle {
                size,
                vector,
                pattern,
            } => {
                let components: String = pattern[..size as usize]
                    .iter()
                    .map(|component| match component {
                        SwizzleComponent::X => 'x',
                        SwizzleComponent::Y => 'y',
                        SwizzleComponent::Z => 'z',
                        SwizzleComponent::W => 'w',
                    })
                    .collect();
                format!("{}.{components}", self.expression(vector)?)
            }
            Expression::FunctionArgument(index) => format!("p{index}"),
            Expression::LocalVariable(variable) => format!("l{}", variable.index()),
            Expression::GlobalVariable(variable) => {
                if let TypeInner::Image { .. } = self.ty(handle) {
                    // Checks what kind of image it is.
                    self.writer
                        .type_name(self.writer.module.global_variables[variable].ty)?;
                    if !self.writer.textures.contains(&variable) {
                        self.writer.textures.push(variable);
                    }
                }
                self.writer.global_name(variable)
            }
            Expression::Load { pointer } => match self.uniform_place(pointer)? {
                Some(place) => {
                    let name = self.type_name(handle)?;
                    self.writer.uniform(&name, &self.ty(pointer), &place)?
                }
                None => self.expression(pointer)?,
            },
            Expression::Access { base, index } => {
                format!("{}[{}]", self.expression(base)?, self.expression(index)?)
            }
            Expression::AccessIndex { base, index } => {
                let value = self.expression(base)?;
                match self.ty(base) {
                    TypeInner::Struct { .. } => format!("{value}.m{index}"),
                    ref ty if is_oblong(ty) => format!("{value}.c{index}"),
                    TypeInner::Vector { .. } => {
                        format!("{value}.{}", ["x", "y", "z", "w"][index as usize])
                    }
                    _ => format!("{value}[{index}]"),
                }
            }
            Expression::ImageSample {
                image,
                coordinate,
                level,
                gather: None,
                array_index: None,
                offset: None,
                depth_ref: None,
                clamp_to_edge: false,
                ..
            } => self.sample(image, coordinate, level)?,
            Expression::ImageLoad {
                image,
                coordinate,
                level: Some(level),
                ..
            } if self.constant_integer(level) == Some(0) => {
                let size = self.image_size(image)?;
                let texture = self.expression(image)?;
                let coordinate = self.expression(coordinate)?;
                let texel = format!("texture2D({texture}, (vec2({coordinate}) + 0.5) / {size})");
                match self.kind(handle) {
                    Some(ScalarKind::Float) => texel,
                    _ => format!("ivec4({texel} * 255.0 + 0.5)"),
                }
            }
            Expression::ImageQuery {
                image,
                query: naga::ImageQuery::Size { level: None },
            } => format!("ivec2({})", self.image_size(image)?),
            Expression::Unary { op, expr } => {
                let is_vector = matches!(self.ty(expr), TypeInner::Vector { .. });
                let value = self.expression(expr)?;
                match op {
                    naga::UnaryOperator::Negate => format!("(-{value})"),
                    naga::UnaryOperator::LogicalNot if is_vector => format!("not({value})"),
                    naga::UnaryOperator::LogicalNot => format!("(!{value})"),
                    naga::UnaryOperator::BitwiseNot => return unsupported("~"),
                }
            }
            Expression::Binary { op, left, right } => self.binary(op, left, right)?,
            Expression::Select {
                condition,
                accept,
                reject,
            } => {
                if matches!(self.ty(condition), TypeInner::Vector { .. }) {
                    return unsupported("a choice for each component");
                }
                format!(
                    "({} ? {} : {})",
                    self.expression(condition)?,
                    self.expression(accept)?,
                    self.expression(reject)?
                )
            }
            Expression::Derivative { axis, expr, .. } => {
                let function = match axis {
                    naga::DerivativeAxis::X => "dFdx",
                    naga::DerivativeAxis::Y => "dFdy",
                    naga::DerivativeAxis::Width => "fwidth",
                };
                format!("{function}({})", self.expression(expr)?)
            }
            Expression::Relational { fun, argument } => {
                let function = match fun {
                    naga::RelationalFunction::All => "all",
                    naga::RelationalFunction::Any => "any",
                    _ => return unsupported(format_args!("{fun:?}")),
                };
                format!("{function}({})", self.expression(argument)?)
            }
            Expression::Math {
                fun,
                arg,
                arg1,
                arg2,
                ..
            } => self.math(handle, fun, arg, arg1, arg2)?,
            Expression::As {
                expr,
                kind,
                convert,
            } => {
                // The size of a texture is a float already.
                if let (Expression::ImageQuery { image, .. }, ScalarKind::Float, None) = (
                    &self.function.expressions[expr],
                    kind,
                    self.names.get(&expr),
                ) {
                    return self.image_size(*image);
                }
                let value = self.expression(expr)?;
                let is_integer = |kind| matches!(kind, ScalarKind::Sint | ScalarKind::Uint);
                let source = self.kind(expr).expect("only scalars and vectors are cast");
                if source == kind || is_integer(source) && is_integer(kind) {
                    value
                } else if convert.is_some() {
                    format!("{}({value})", self.type_name(handle)?)
                } else if kind == ScalarKind::Float && self.writer.stage == ShaderStage::Vertex {
                    self.writer.helper(
                        "float w_float(int bits) { float v = float(bits); \
                         float s = v < 0.0 ? -1.0 : 1.0; \
                         v = (v < 0.0 ? v + 2147483648.0 : v) / 8388608.0; \
                         return s * (1.0 + fract(v)) * exp2(floor(v) - 127.0); }"
                            .to_owned(),
                    );
                    let components = match self.ty(expr) {
                        TypeInner::Vector { size, .. } => {
                            &[".x", ".y", ".z", ".w"][..size as usize]
                        }
                        _ => &[""],
                    };
                    let values: Vec<_> = components
                        .iter()
                        .map(|component| format!("w_float({value}{component})"))
                        .collect();
                    format!("{}({})", self.type_name(handle)?, values.join(", "))
                } else {
                    return unsupported("casts between the bits of floats and integers here");
                }
            }
            ref other => return unsupported(format_args!("the expression {other:?}")),
        })
    }

    /// Where a pointer points to, if that is in a uniform block.
    fn uniform_place(&mut self, pointer: Handle<Expression>) -> Result<Option<UniformPlace>> {
        let module = self.writer.module;
        let (base, step) = match self.function.expressions[pointer] {
            Expression::GlobalVariable(variable) => {
                let space = module.global_variables[variable].space;
                return Ok((space == AddressSpace::Uniform).then(|| UniformPlace {
                    variable,
                    offset: 0,
                    index: String::new(),
                    reach: 0,
                }));
            }
            Expression::Access { base, index } => (base, Err(index)),
            Expression::AccessIndex { base, index } => (base, Ok(index)),
            _ => return Ok(None),
        };
        let Some(mut place) = self.uniform_place(base)? else {
            return Ok(None);
        };
        let (stride, count) = match self.ty(base) {
            TypeInner::Struct { members, .. } => {
                let index = step.expect("members have a constant index");
                place.offset += members[index as usize].offset;
                return Ok(Some(place));
            }
            TypeInner::Array {
                stride,
                size: naga::ArraySize::Constant(count),
                ..
            } => (stride, count.get()),
            TypeInner::Matrix { columns, rows, .. } => (column_stride(rows), columns as u32),
            _ => (4, 4),
        };
        match step {
            Ok(index) => place.offset += index * stride,
            Err(index) if stride % 16 == 0 => {
                let index = self.expression(index)?;
                write!(place.index, "{index} * {} + ", stride / 16).unwrap();
                place.reach += (count - 1) * stride;
            }
            Err(_) => return unsupported("a variable component of a uniform"),
        }
        Ok(Some(place))
    }

    /// The uniform with the size of a texture.
    fn image_size(&mut self, image: Handle<Expression>) -> Result<String> {
        if !matches!(
            self.function.expressions[image],
            Expression::GlobalVariable(_)
        ) {
            return unsupported("the size of a texture that is an argument");
        }
        Ok(format!("{}_size", self.expression(image)?))
    }

    fn sample(
        &mut self,
        image: Handle<Expression>,
        coordinate: Handle<Expression>,
        level: naga::SampleLevel,
    ) -> Result<String> {
        use naga::SampleLevel as Level;

        match level {
            Level::Bias(_) => return unsupported("sampling with a bias"),
            Level::Exact(level)
                if !matches!(
                    self.function.expressions[level],
                    Expression::Literal(Literal::F32(0.0))
                ) =>
            {
                return unsupported("sampling a mip level other than the first");
            }
            // The gradients of the coordinate choose the level, at worst a smaller one along seams.
            // The functions that take a level or gradients are an extension, and
            // `texture2DGradEXT` is broken on Mali-400.
            Level::Auto | Level::Gradient { .. } | Level::Zero | Level::Exact(_) => {}
        }
        Ok(format!(
            "texture2D({}, {})",
            self.expression(image)?,
            self.expression(coordinate)?
        ))
    }

    fn binary(
        &mut self,
        op: Bo,
        left: Handle<Expression>,
        right: Handle<Expression>,
    ) -> Result<String> {
        let is_vector = matches!(self.ty(left), TypeInner::Vector { .. });
        let kind = self.kind(left);
        let is_integer = matches!(kind, Some(ScalarKind::Sint | ScalarKind::Uint));

        match op {
            Bo::ShiftLeft | Bo::ShiftRight => {
                let bits = i64::from(self.writer.integer_bits());
                let count = self.constant_integer(right);
                let Some(count) = count.filter(|count| (0..=bits).contains(count)) else {
                    return unsupported("shifts by a variable or that many bits");
                };
                let value = self.expression(left)?;
                return Ok(match op {
                    Bo::ShiftLeft => format!("({value} * {})", 1 << count),
                    _ => self.shift_right(&value, count as u32),
                });
            }
            Bo::And if is_integer => {
                let Some(mask) = self.constant_integer(right) else {
                    return unsupported("masks that are not constant");
                };
                // All higher bits together are exact, as in `x & !1`, but not some of them.
                let bits = self.writer.integer_bits();
                if ![0, u32::MAX >> bits].contains(&(mask as u32 >> bits)) {
                    return unsupported("masks of single bits that high");
                }
                let value = self.expression(left)?;
                return Ok(self.mask(&value, mask as u32));
            }
            Bo::And | Bo::InclusiveOr | Bo::ExclusiveOr => {
                return unsupported("bit operations other than shifts and masks");
            }
            _ => {}
        }

        let (a, b) = (self.expression(left)?, self.expression(right)?);
        if is_oblong(&self.ty(left)) || is_oblong(&self.ty(right)) {
            return unsupported("operations with a matrix that is not square");
        }
        let comparison = match op {
            Bo::Equal => "equal",
            Bo::NotEqual => "notEqual",
            Bo::Less => "lessThan",
            Bo::LessEqual => "lessThanEqual",
            Bo::Greater => "greaterThan",
            Bo::GreaterEqual => "greaterThanEqual",
            Bo::Modulo => {
                let ty = match self.ty(left) {
                    TypeInner::Vector { .. } => self.type_name(left)?,
                    _ => self.type_name(right)?,
                };
                if !is_integer {
                    self.trunc(&ty);
                }
                let quotient = if is_integer {
                    "a / b"
                } else {
                    "w_trunc(a / b)"
                };
                self.writer.helper(format!(
                    "{ty} w_mod({ty} a, {ty} b) {{ return a - {quotient} * b; }}"
                ));
                return Ok(format!("w_mod({ty}({a}), {ty}({b}))"));
            }
            _ => {
                return Ok(format!(
                    "({a} {} {b})",
                    naga::back::binary_operation_str(op)
                ))
            }
        };
        Ok(match is_vector {
            true => format!("{comparison}({a}, {b})"),
            false => format!("({a} {} {b})", naga::back::binary_operation_str(op)),
        })
    }

    fn trunc(&mut self, ty: &str) {
        self.writer.helper(format!(
            "{ty} w_trunc({ty} v) {{ return sign(v) * floor(abs(v)); }}"
        ));
    }

    /// Rounds down, as integers with bits do. GLSL's division rounds to zero.
    fn shift_right(&mut self, value: &str, count: u32) -> String {
        if count == 0 {
            return value.to_owned();
        }
        self.writer
            .helper("int w_shift(int a, float b) { return int(floor(float(a) / b)); }".to_owned());
        format!("w_shift({value}, {}.0)", 1 << count)
    }

    /// The bits of a value that `mask` has too.
    fn mask(&mut self, value: &str, mask: u32) -> String {
        let mut parts = Vec::new();
        let mut rest = mask;
        while rest != 0 {
            let first = rest.trailing_zeros();
            let count = (rest >> first).trailing_ones();
            let mut part = self.shift_right(value, first);
            if first + count == 32 {
                rest = 0;
            } else {
                rest &= !(((1 << count) - 1) << first);
                // GLSL's `mod` rounds down, too.
                self.writer.helper(
                    "int w_low(int a, float b) { return int(mod(float(a), b)); }".to_owned(),
                );
                part = format!("w_low({part}, {}.0)", 1 << count);
            }
            parts.push(match first {
                0 => part,
                _ => format!("{part} * {}", 1 << first),
            });
        }
        if parts.is_empty() {
            parts.push("0".to_owned());
        }
        format!("({})", parts.join(" + "))
    }

    fn math(
        &mut self,
        handle: Handle<Expression>,
        fun: naga::MathFunction,
        arg: Handle<Expression>,
        arg1: Option<Handle<Expression>>,
        arg2: Option<Handle<Expression>>,
    ) -> Result<String> {
        use naga::MathFunction as M;

        let is_float = self.kind(arg) == Some(ScalarKind::Float);
        let ty = self.type_name(handle)?;
        let mut arguments = vec![self.expression(arg)?];
        for argument in [arg1, arg2].into_iter().flatten() {
            arguments.push(self.expression(argument)?);
        }
        let name = format!("{fun:?}").to_lowercase();
        let function = match fun {
            M::Abs | M::Min | M::Max | M::Clamp | M::Sign | M::Dot => name.as_str(),
            _ if !is_float => return unsupported(format_args!("{fun:?} for integers")),
            M::Cos | M::Sin | M::Tan | M::Acos | M::Asin | M::Atan => &name,
            M::Exp | M::Exp2 | M::Log | M::Log2 | M::Pow | M::Sqrt | M::InverseSqrt => &name,
            M::Ceil | M::Floor | M::Fract | M::Mix | M::Step | M::SmoothStep => &name,
            M::Cross | M::Distance | M::Length | M::Normalize | M::Reflect => &name,
            M::Atan2 => "atan",
            M::Round => return Ok(format!("floor({} + 0.5)", arguments[0])),
            M::Saturate => return Ok(format!("clamp({}, 0.0, 1.0)", arguments[0])),
            M::Trunc => {
                self.trunc(&ty);
                "w_trunc"
            }
            M::Transpose => {
                let Ok(size) = ty[3..].parse::<usize>() else {
                    return unsupported("the transpose of a matrix that is not square");
                };
                let cells: Vec<_> = (0..size * size)
                    .map(|cell| format!("m[{}][{}]", cell % size, cell / size))
                    .collect();
                self.writer.helper(format!(
                    "{ty} w_transpose({ty} m) {{ return {ty}({}); }}",
                    cells.join(", ")
                ));
                "w_transpose"
            }
            _ => return unsupported(format_args!("{fun:?}")),
        };
        if is_float {
            return Ok(format!("{function}({})", arguments.join(", ")));
        }
        // These built-ins only take floats.
        let float = float_type(&self.ty(arg))?;
        let arguments: Vec<_> = arguments.iter().map(|a| format!("{float}({a})")).collect();
        Ok(format!("{ty}({function}({}))", arguments.join(", ")))
    }
}
