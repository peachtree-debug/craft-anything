//! An instruction that uses the result of a compare without branching (`setcc`, `cmovcc`, `csel`,
//! `adc`, a conditional A32 instruction) must not lose the compare in pseudo-C.
use craft_anything_disasm::{Image, Limits, NoControl, Program, pseudo};
use craft_anything_formats::Arch;
use std::sync::Arc;

fn lift(arch: Arch, bytes: &[u8]) -> String {
    let image = Image::raw(Arc::from(bytes), arch, 0x1000);
    let program = Program::analyze(&image, &Limits { scan_prologues: false, ..Limits::default() }, &NoControl).unwrap();
    pseudo::lift(&image, &program, program.functions.get(&0x1000).unwrap(), &|_| None).text
}

fn x64(bytes: &[u8]) -> String {
    lift(Arch::X86_64, bytes)
}

fn words(arch: Arch, words: &[u32]) -> String {
    lift(arch, &words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())
}

#[test]
fn x86_setcc_keeps_its_comparison() {
    // cmp ecx, 0x1234; sete al; movzx eax, al; ret
    let t = x64(&[0x81, 0xf9, 0x34, 0x12, 0, 0, 0x0f, 0x94, 0xc0, 0x0f, 0xb6, 0xc0, 0xc3]);
    assert!(t.contains("al = ecx == 0x1234;"), "{t}");
}

/// `cmovge eax, ecx` came out as the unconditional `eax = ecx;`.
#[test]
fn x86_cmov_is_conditional_and_keeps_the_other_value() {
    // mov eax, edx; cmp edi, esi; cmovge eax, ecx; ret
    let t = x64(&[0x89, 0xd0, 0x39, 0xf7, 0x0f, 0x4d, 0xc1, 0xc3]);
    assert!(t.contains("eax = edx;") && t.contains("eax = (edi >= esi) ? ecx : eax;"), "{t}");
}

/// When the move doesn't happen the old value stays, so a call's result in it is used.
#[test]
fn x86_cmov_reads_the_value_it_may_keep() {
    // call f; test rbx, rbx; cmove rax, rdx; ret; f: ret
    let t = x64(&[0xe8, 0x08, 0, 0, 0, 0x48, 0x85, 0xdb, 0x48, 0x0f, 0x44, 0xc2, 0xc3, 0xc3]);
    assert!(t.contains("rax = sub_100d(") && t.contains("rax = (rbx == 0) ? rdx : rax;"), "{t}");
}

/// The compared values changed before the flags were used: naming them there would be wrong, so the
/// instruction stays as assembly and says which compare it uses.
#[test]
fn a_compare_whose_operands_changed_is_named_not_recomputed() {
    // cmp dword ptr [rdi], 9; mov dword ptr [rdi], 0; sete al; ret
    let memory = x64(&[0x83, 0x3f, 0x09, 0xc7, 0x07, 0, 0, 0, 0, 0x0f, 0x94, 0xc0, 0xc3]);
    // cmp edi, 5; mov edi, esi; sete al; ret
    let register = x64(&[0x83, 0xff, 0x05, 0x89, 0xf7, 0x0f, 0x94, 0xc0, 0xc3]);
    for t in [memory, register] {
        assert!(!t.contains("al = ") && t.contains("__asm(\"sete al\"); /* flags from cmp "), "{t}");
    }
}

/// `dil = esi == 5` can't be folded into the call once `esi` holds the next argument.
#[test]
fn a_condition_is_not_folded_past_a_write_to_its_operands() {
    // cmp esi, 5; sete dil; mov esi, 7; call next; next: ret
    let t = x64(&[0x83, 0xfe, 0x05, 0x40, 0x0f, 0x94, 0xc7, 0xbe, 0x07, 0, 0, 0, 0xe8, 0, 0, 0, 0, 0xc3]);
    assert!(t.contains("dil = esi == 5;") && !t.contains("(esi == 5"), "{t}");
}

/// Conditions that are not a plain comparison of what the lifter shows keep the assembly.
#[test]
fn conditions_without_a_c_form_name_the_instruction_that_set_the_flags() {
    // sub edi, 5; setb al; ret: the borrow, not `edi < 0`
    let borrow = x64(&[0x83, 0xef, 0x05, 0x0f, 0x92, 0xc0, 0xc3]);
    assert!(borrow.contains("__asm(\"setb al\"); /* flags from sub edi, 5 */"), "{borrow}");
    // add rax, rdx; adc rcx, rsi; ret: `rcx += rsi` would lose the carry
    let carry = x64(&[0x48, 0x01, 0xd0, 0x48, 0x11, 0xf1, 0xc3]);
    assert!(!carry.contains("rcx += rsi") && carry.contains("/* flags from add rax, rdx */"), "{carry}");
}

/// `neg` sets the flags too: the absolute-value idiom tests its result.
#[test]
fn x86_neg_is_a_flag_source() {
    // mov eax, edi; neg eax; cmovs eax, edi; ret
    let t = x64(&[0x89, 0xf8, 0xf7, 0xd8, 0x0f, 0x48, 0xc7, 0xc3]);
    assert!(t.contains("eax = (eax < 0) ? edi : eax;"), "{t}");
}

#[test]
fn aarch64_conditional_selects_keep_their_comparison() {
    // cmp w0, w1; cset w0, gt; ret
    let cset = words(Arch::Aarch64, &[0x6b01_001f, 0x1a9f_d7e0, 0xd65f_03c0]);
    assert!(cset.contains("w0 = w0 > w1;"), "{cset}");
    // cmp w0, w1; csel w0, w2, w3, lt; ret
    let csel = words(Arch::Aarch64, &[0x6b01_001f, 0x1a83_b040, 0xd65f_03c0]);
    assert!(csel.contains("w0 = (w0 < w1) ? w2 : w3;"), "{csel}");
    // subs w8, w0, w1; cneg w0, w8, mi; ret
    let cneg = words(Arch::Aarch64, &[0x6b01_0008, 0x5a88_5500, 0xd65f_03c0]);
    assert!(cneg.contains("w0 = (w8 >= 0) ? w8 : -w8;"), "{cneg}");
    // cmp w0, #5; ccmp w1, #0, #4, ne; cset w0, eq; ret: two compares, no single condition
    let ccmp = words(Arch::Aarch64, &[0x7100_141f, 0x7a40_1824, 0x1a9f_17e0, 0xd65f_03c0]);
    assert!(ccmp.contains("/* flags from cmp w0, #0x5 */") && ccmp.contains("/* flags from ccmp "), "{ccmp}");
}

/// `movne r0, r1` came out as the unconditional `r0 = r1;`.
#[test]
fn arm32_conditional_instructions_are_not_shown_as_unconditional() {
    // cmp r0, #5; movne r0, r1; bx lr
    let t = words(Arch::Arm, &[0xe350_0005, 0x11a0_0001, 0xe12f_ff1e]);
    assert!(!t.contains("r0 = r1;") && t.contains("/* flags from cmp r0, "), "{t}");
}
