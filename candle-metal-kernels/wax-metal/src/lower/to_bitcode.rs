//! LLVM bitcode writer scaffolding.

use crate::bitcode::func::Body;
use crate::bitcode::metadata::{KernelArg, KernelMetadata};
use crate::bitcode::{Const, Module, Ty};
use crate::profile::TargetProfile;

/// Why bitcode encoding failed
// TODO: Rename to something like `EncodingError`.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Unsupported {
    #[error("unmapped opcode `{0}`")]
    Opcode(String),
    #[error("undeclared callee `{0}`")]
    UnknownCallee(String),
    #[error("unmapped type `{0}`")]
    Type(String),
    #[error("unresolved value at `{op}`{at}", at = .loc.as_deref().map(|l| format!(" ({l})")).unwrap_or_default())]
    UnresolvedValue { op: String, loc: Option<String> },
    #[error("`{op}` has no `{attr}`")]
    MissingAttr {
        op: &'static str,
        attr: &'static str,
    },
}

impl Unsupported {
    pub(crate) fn missing(op: &'static str, attr: &'static str) -> Self {
        Unsupported::MissingAttr { op, attr }
    }
}

/// Prototype function. LLVM `declare`.
// TODO: Rename to something like `Prototype`/`Declare`. Maybe mix `Func` in.
#[derive(Clone)]
pub struct Callee {
    pub name: String,
    pub ret: Ty,
    pub params: Vec<Ty>,
    /// Potential section reference needed by driver to supply section body at pipeline creation.
    /// MPP uses `"air.externally_defined"` for tensorops primitives.
    pub section: Option<&'static str>,
}

impl Callee {
    pub fn new(name: impl AsRef<str>, ret: Ty, params: Vec<Ty>) -> Self {
        Self {
            name: name.as_ref().to_string(),
            ret,
            params,
            section: None,
        }
    }
    pub fn in_section(mut self, section: &'static str) -> Self {
        self.section = Some(section);
        self
    }
    pub fn ty(&self) -> Ty {
        Ty::Func {
            ret: Box::new(self.ret.clone()),
            params: self.params.clone(),
            vararg: false,
        }
    }
}

/// A Metal function constant the driver supplies at pipeline creation.
#[derive(Clone, Debug)]
pub struct FunctionConstant {
    pub name: String,
    pub ty: Ty,
    pub align: u32,
    /// `air.function_constants` type name spelling.
    pub type_name: String,
    /// `MTLDataType`, as the metallib's `CNST` tag records it.
    pub data_type: u8,
    /// The N in `[[function_constant(N)]]`. Index the host binds against.
    pub index: u16,
}

impl FunctionConstant {
    pub fn boolean(name: impl Into<String>, index: u16) -> Self {
        Self {
            name: name.into(),
            ty: Ty::Int(8),
            align: 1,
            type_name: "bool".into(),
            data_type: 53,
            index,
        }
    }
    pub fn int(name: impl Into<String>, index: u16) -> Self {
        Self {
            name: name.into(),
            ty: Ty::Int(32),
            align: 4,
            type_name: "int".into(),
            data_type: 29,
            index,
        }
    }

    /// How the metallib container must declare it.
    pub fn declaration(&self) -> crate::metallib::Constant {
        crate::metallib::Constant {
            name: self.name.trim_start_matches('@').to_string(),
            data_type: self.data_type,
            index: self.index,
        }
    }
}

/// Module under bitcode assembly
pub struct BitcodeModuleAssembler<'a> {
    callees: Vec<Callee>,
    fcs: Vec<FunctionConstant>,
    globals: Vec<(String, Ty, u32)>,
    kernels: Vec<BuiltKernel<'a>>,
    profile: &'a TargetProfile,
}

impl<'a> BitcodeModuleAssembler<'a> {
    pub fn new(profile: &'a TargetProfile) -> Self {
        Self::with_function_constants(profile, Vec::new())
    }

    /// `new` with provided function constants.
    /// Declaring these first ensures makes function constants are not shifted after other globals.
    /// [`BitcodeModuleAssembler::declare_global`] accounts for the offset.
    pub fn with_function_constants(profile: &'a TargetProfile, fcs: Vec<FunctionConstant>) -> Self {
        BitcodeModuleAssembler {
            callees: Vec::new(),
            fcs,
            globals: Vec::new(),
            kernels: Vec::new(),
            profile,
        }
    }

    /// Value id of the function constant declared at `index`, for `Val::Global`.
    pub fn function_constant_idx(&self, name: &str) -> Option<u32> {
        self.fcs
            .iter()
            .position(|f| f.name == name)
            .map(|i| i as u32)
    }

    /// Get or insert callee, returning index.
    pub fn declare_callee(&mut self, c: Callee) -> u32 {
        match self.callees.iter().position(|x| x.name == c.name) {
            Some(i) => i as u32,
            None => {
                self.callees.push(c);
                (self.callees.len() - 1) as u32
            }
        }
    }

    /// Get or insert global, returning index.
    pub fn declare_global(&mut self, name: String, ty: Ty, count: u32) -> u32 {
        let base = self.fcs.len() as u32;
        match self.globals.iter().position(|g| g.0 == name) {
            Some(i) => base + i as u32,
            None => {
                self.globals.push((name, ty, count));
                base + (self.globals.len() - 1) as u32
            }
        }
    }

    /// Get callee index by name, if present.
    pub fn callee_idx(&self, name: &str) -> Option<u32> {
        self.callees
            .iter()
            .position(|c| c.name == name)
            .map(|i| i as u32)
    }

    /// Get the value id of any module-scope symbol, constant or global.
    pub fn symbol_idx(&self, name: &str) -> Option<u32> {
        self.function_constant_idx(name)
            .or_else(|| self.global_idx(name))
    }

    /// Get global index by name, if present.
    pub fn global_idx(&self, name: &str) -> Option<u32> {
        self.globals
            .iter()
            .position(|g| g.0 == name)
            .map(|i| self.fcs.len() as u32 + i as u32)
    }

    /// Add a kernel to the bitcode module.
    ///
    /// The default `Ty::Int(64)` pinned type is there simply to ensure our type table is ordered
    /// that same way Metal does.
    pub fn add_kernel(
        &mut self,
        name: &'a str,
        param_types: Vec<Ty>,
        args: &'a [KernelArg],
        body: Body,
        threads: Option<usize>,
    ) {
        self.add_kernel_pinning(name, param_types, args, body, vec![Ty::Int(64)], threads);
    }

    pub fn add_kernel_pinning(
        &mut self,
        name: &'a str,
        param_types: Vec<Ty>,
        args: &'a [KernelArg],
        body: Body,
        pinned_types: Vec<Ty>,
        threads: Option<usize>,
    ) {
        self.kernels.push(BuiltKernel {
            name,
            param_types,
            args,
            body,
            pinned_types,
            threads,
        });
    }

    /// Assembled module, before serialisation.
    pub fn build(self) -> Result<Module, Unsupported> {
        build_bitcode_module(
            &self.callees,
            self.kernels,
            &self.globals,
            &self.fcs,
            self.profile,
        )
    }

    /// Build and emit as bitcode.
    pub fn finish(self) -> Result<Vec<u8>, Unsupported> {
        self.build()?.to_bitcode().map_err(uninterned)
    }
}

/// One built kernel of a module.
pub struct BuiltKernel<'a> {
    pub name: &'a str,
    pub param_types: Vec<Ty>,
    pub args: &'a [KernelArg],
    pub body: Body,
    /// Type table is ordered by usage. Pinning types allows us to ensure correct ordering.
    pub pinned_types: Vec<Ty>,
    /// See [`KernelMetadata::threads`].
    pub threads: Option<usize>,
}

// TODO: Only used in tests. Remove.
pub fn bitcode_with_kernels(
    callees: &[Callee],
    kernels: Vec<BuiltKernel>,
    tg_globals: &[(String, Ty, u32)],
    profile: &TargetProfile,
) -> Result<Vec<u8>, Unsupported> {
    build_bitcode_module(callees, kernels, tg_globals, &[], profile)?
        .to_bitcode()
        .map_err(uninterned)
}

/// Returns the built bitcode module, before serialization.
/// Globals, function prototypes, kernel bodies, and metadata.
pub fn build_bitcode_module(
    callees: &[Callee],
    kernels: Vec<BuiltKernel>,
    tg_globals: &[(String, Ty, u32)],
    fcs: &[FunctionConstant],
    profile: &TargetProfile,
) -> Result<Module, Unsupported> {
    let mut m = Module::new(profile.triple(), profile.datalayout());
    let ia = m.intrinsic_attrs();
    let ka = m.kernel_attrs();

    // Function constants are globals too, and go first so that constant `i` is global `i`.
    for fc in fcs {
        m.function_constant(fc.name.trim_start_matches('@'), fc.ty.clone(), fc.align);
        m.types.intern(&Ty::ptr(fc.ty.clone(), 2));
    }
    // Globals
    for (name, elem, count) in tg_globals {
        // Strip `@` prefix for symbol table.
        m.threadgroup_global(name.trim_start_matches('@'), elem.clone(), *count as u64);
    }
    // Function prototypes.
    for c in callees {
        let ty = c.ty();
        // Strip `@` prefix for symbol table.
        let name = c.name.trim_start_matches('@');
        match c.section {
            Some(sec) => m.declare_in_section(name, ty, true, ia, sec),
            None => m.declare(name, ty, true, ia),
        }
    }
    // Validate all kernel bodies.
    for k in &kernels {
        k.body
            .validate()
            .map_err(|e| Unsupported::Opcode(format!("{}: {e}", k.name)))?;
    }

    // Kernel entry functions.
    let mut slots = Vec::new();
    for k in &kernels {
        let kty = Ty::Func {
            ret: Box::new(Ty::Void),
            params: k.param_types.clone(),
            vararg: false,
        };
        let entry_slot = m.funcs.len();
        m.declare(k.name, kty, false, ka);
        for t in &k.pinned_types {
            m.types.intern(t);
        }
        slots.push(entry_slot);
    }
    let const_base = m.const_base();
    for (i, k) in kernels.into_iter().enumerate() {
        let entry_slot = slots[i];
        let kty = Ty::Func {
            ret: Box::new(Ty::Void),
            params: k.param_types.clone(),
            vararg: false,
        };
        let mut body = k.body;

        // `!llvm.loop` unroll hints.
        // TODO: extract?
        if !body.loop_hints.is_empty() {
            let kind = m.md_kinds.intern("llvm.loop");
            let enable = m.md.string("llvm.loop.unroll.enable");
            let enable_node = m.md.tuple(&[enable]);
            let count_key = m.md.string("llvm.loop.unroll.count");
            let hints = std::mem::take(&mut body.loop_hints);
            for (idx, count) in hints {
                m.types.intern(&Ty::Int(32));
                let cid = m.consts.intern(Const::Int(Ty::Int(32), count as i64));
                let cval = m.md.value(Ty::Int(32), const_base + cid);
                let count_node = m.md.tuple(&[count_key, cval]);
                let loop_id = m.md.distinct_node();
                m.md.set_node(loop_id, &[loop_id.into(), enable_node, count_node]);
                body.attach(idx, kind, loop_id.into());
            }
        }
        m.set_body(entry_slot, body);

        let km = KernelMetadata {
            entry_value_id: m.func_value_id(entry_slot as u32),
            entry_fn_ptr_ty: Ty::ptr(kty, 0),
            args: k.args,
            air_version: profile.air_version,
            language_version: profile.language_version,
            limits: profile.limits,
            producer: "wax-metal",
            threads: k.threads,
        };
        let mut md = std::mem::take(&mut m.md);
        let mut consts = std::mem::take(&mut m.consts);
        let mut types = std::mem::take(&mut m.types);
        km.build(&mut md, &mut consts, &mut types, const_base);
        types.intern(&km.entry_fn_ptr_ty);
        m.md = md;
        m.consts = consts;
        m.types = types;
    }

    if !fcs.is_empty() {
        m.types.intern(&Ty::Int(32));
        let mut nodes = Vec::new();
        for (slot, fc) in fcs.iter().enumerate() {
            let ptr = m.md.value(Ty::ptr(fc.ty.clone(), 2), slot as u32);
            let tn = m.md.string(&fc.type_name);
            let nm = m.md.string(fc.name.trim_start_matches('@'));
            let cid = m.consts.intern(Const::Int(Ty::Int(32), fc.index as i64));
            let idx = m.md.value(Ty::Int(32), const_base + cid);
            nodes.push(m.md.tuple(&[ptr, tn, nm, idx]));
        }
        m.md.named("air.function_constants", &nodes);
    }

    // Module built. Validate before returning.
    m.check_types().map_err(uninterned)?;
    Ok(m)
}

fn uninterned(e: String) -> Unsupported {
    Unsupported::Type(format!("{e} (the writer would have panicked)"))
}

#[cfg(test)]
mod tests {
    use super::{
        BitcodeModuleAssembler, BuiltKernel, Callee, FunctionConstant, build_bitcode_module,
    };
    use crate::bitcode::Ty;
    use crate::bitcode::func::{Body, Inst};
    use crate::profile::{Platform, TargetProfile};

    fn profile() -> TargetProfile {
        TargetProfile::new(Platform::MacOS, 26, 0)
    }

    fn empty_body() -> Body {
        let mut b = Body::new(0);
        b.num_blocks = 1;
        b.push(Inst::Ret(None));
        b
    }

    fn built<'a>(name: &'a str, params: Vec<Ty>) -> BuiltKernel<'a> {
        BuiltKernel {
            name,
            param_types: params,
            args: &[],
            body: empty_body(),
            pinned_types: vec![Ty::Int(64)],
            threads: None,
        }
    }

    #[test]
    fn module_declaration_order_is_correct() {
        // globals, function prototypes, then kernels.
        let callees = vec![Callee {
            name: "@air.fast_exp.f32".into(),
            ret: Ty::Float,
            params: vec![Ty::Float],
            section: None,
        }];
        let globals = vec![("@scratch".to_string(), Ty::Float, 64u32)];
        let m = build_bitcode_module(
            &callees,
            vec![built("k", vec![Ty::ptr(Ty::Float, 1)])],
            &globals,
            &[],
            &profile(),
        )
        .expect("module assembles");

        assert_eq!(m.globals.len(), 1);
        assert_eq!(m.funcs.len(), 2);
        assert!(m.funcs[0].is_proto, "function prototype first");
        assert!(!m.funcs[1].is_proto, "kernel second");
        assert_eq!(m.triple, profile().triple());
    }

    fn function_constants_module(fcs: Vec<FunctionConstant>) -> crate::bitcode::Module {
        use crate::bitcode::func::{Val, cast};
        use crate::bitcode::metadata::{Access, KernelArg};

        let convert = Callee::new("air.convert.f.f32.s.i32", Ty::Float, vec![Ty::Int(32)]);
        let fnty = convert.ty();
        let mut b = Body::new(1);
        let store = |b: &mut Body, g: u32, ty: Ty, align: u32, at: i64| {
            let raw = b.push(Inst::Load {
                ptr: Val::Global(g),
                ty: ty.clone(),
                align,
            });
            let wide = match ty {
                Ty::Int(32) => raw.unwrap(),
                _ => b
                    .push(Inst::Cast {
                        op: cast::ZEXT,
                        val: raw.unwrap(),
                        to: Ty::Int(32),
                    })
                    .unwrap(),
            };
            let f = b.push(Inst::Call {
                fnty: fnty.clone(),
                callee: Val::Func(0),
                args: vec![wide],
                returns_value: true,
                fast: false,
            });
            let slot = if at == 0 {
                Val::Arg(0)
            } else {
                let i = b.iconst(Ty::Int(64), at);
                b.push(Inst::Gep {
                    inbounds: true,
                    elem: Ty::Float,
                    ptr: Val::Arg(0),
                    indices: vec![i],
                })
                .unwrap()
            };
            b.push(Inst::Store {
                ptr: slot,
                val: f.unwrap(),
                align: 4,
            });
        };
        store(&mut b, 0, Ty::Int(8), 1, 0);
        store(&mut b, 1, Ty::Int(32), 4, 1);
        b.push(Inst::Ret(None));

        let args = [KernelArg::Buffer {
            index: 0,
            address_space: 1,
            access: Access::ReadWrite,
            elem_size: 4,
            elem_align: 4,
            type_name: "float".into(),
            name: "out".into(),
        }];
        let profile = TargetProfile::new(Platform::MacOS, 26, 0);
        let mut a = BitcodeModuleAssembler::with_function_constants(&profile, fcs);
        a.declare_callee(convert);
        a.add_kernel(
            "function_constants_module",
            vec![Ty::ptr(Ty::Float, 1)],
            &args,
            b,
            None,
        );
        a.build().expect("module assembles")
    }

    #[test]
    fn function_constants_precede_threadgroup_globals() {
        let profile = TargetProfile::new(Platform::MacOS, 26, 0);
        let mut a = BitcodeModuleAssembler::with_function_constants(
            &profile,
            vec![FunctionConstant::boolean("align_k", 202)],
        );
        assert_eq!(
            a.declare_global("@scratch".into(), Ty::Float, 64),
            1,
            "a threadgroup global sits after the constants"
        );
        assert_eq!(a.global_idx("@scratch"), Some(1));
        assert_eq!(a.function_constant_idx("align_k"), Some(0));
    }

    #[test]
    fn kernel_reads_function_constants_correctly() {
        let fcs = vec![
            FunctionConstant::boolean("align_k", 202),
            FunctionConstant::int("tile_n", 210),
        ];
        let decls: Vec<_> = fcs.iter().map(FunctionConstant::declaration).collect();
        let mut m = function_constants_module(fcs);
        assert_eq!(m.globals.len(), 2);
        assert!(m.globals.iter().all(|g| g.externally_initialized));
        let bc = m.to_bitcode().expect("serialises");
        let profile = TargetProfile::new(Platform::MacOS, 26, 0);
        let _lib = crate::metallib::wrap_with_constants(
            &bc,
            &[crate::metallib::Function::kernel("fc_probe")],
            &decls,
            &profile,
        );
    }
}
