push   rbp
mov    rbp,rsp
cmp    rdx,0x20
jae    10025ef <sm_dot_f32u8+0x5f>
xorps  xmm0,xmm0
xor    ecx,ecx
xorps  xmm2,xmm2
xorps  xmm1,xmm1
xorps  xmm3,xmm3
mov    rax,rcx
or     rax,0x4
cmp    rax,rdx
ja     1002757 <sm_dot_f32u8+0x1c7>
xorps  xmm4,xmm4
nop    DWORD PTR [rax+rax*1+0x0]
movups xmm5,XMMWORD PTR [rdi+rcx*4]
movd   xmm6,DWORD PTR [rsi+rcx*1]
punpcklbw xmm6,xmm4
punpcklwd xmm6,xmm4
cvtdq2ps xmm6,xmm6
mulps  xmm6,xmm5
addps  xmm3,xmm6
lea    rax,[rcx+0x4]
add    rcx,0x8
cmp    rcx,rdx
mov    rcx,rax
jbe    10025c0 <sm_dot_f32u8+0x30>
jmp    100275a <sm_dot_f32u8+0x1ca>
pxor   xmm6,xmm6
xor    ecx,ecx
xorps  xmm4,xmm4
xorps  xmm7,xmm7
xorps  xmm3,xmm3
xorps  xmm5,xmm5
xorps  xmm1,xmm1
xorps  xmm0,xmm0
xorps  xmm2,xmm2
xorps  xmm8,xmm8
xchg   ax,ax
mov    rax,rcx
movd   xmm9,DWORD PTR [rsi+rcx*1]
punpcklbw xmm9,xmm6
punpcklwd xmm9,xmm6
cvtdq2ps xmm9,xmm9
movups xmm10,XMMWORD PTR [rdi+rcx*4]
mulps  xmm10,xmm9
addps  xmm3,xmm10
movups xmm9,XMMWORD PTR [rdi+rcx*4+0x10]
movups xmm10,XMMWORD PTR [rdi+rcx*4+0x20]
movups xmm11,XMMWORD PTR [rdi+rcx*4+0x30]
movd   xmm12,DWORD PTR [rsi+rcx*1+0x4]
punpcklbw xmm12,xmm6
punpcklwd xmm12,xmm6
cvtdq2ps xmm12,xmm12
mulps  xmm12,xmm9
addps  xmm5,xmm12
movd   xmm9,DWORD PTR [rsi+rcx*1+0x8]
punpcklbw xmm9,xmm6
punpcklwd xmm9,xmm6
cvtdq2ps xmm9,xmm9
mulps  xmm9,xmm10
addps  xmm1,xmm9
movd   xmm9,DWORD PTR [rsi+rcx*1+0xc]
punpcklbw xmm9,xmm6
punpcklwd xmm9,xmm6
cvtdq2ps xmm9,xmm9
mulps  xmm9,xmm11
addps  xmm0,xmm9
movups xmm9,XMMWORD PTR [rdi+rcx*4+0x40]
movd   xmm10,DWORD PTR [rsi+rcx*1+0x10]
punpcklbw xmm10,xmm6
punpcklwd xmm10,xmm6
cvtdq2ps xmm10,xmm10
mulps  xmm10,xmm9
addps  xmm2,xmm10
movups xmm9,XMMWORD PTR [rdi+rcx*4+0x50]
movd   xmm10,DWORD PTR [rsi+rcx*1+0x14]
punpcklbw xmm10,xmm6
punpcklwd xmm10,xmm6
cvtdq2ps xmm10,xmm10
mulps  xmm10,xmm9
addps  xmm8,xmm10
movups xmm9,XMMWORD PTR [rdi+rcx*4+0x60]
movd   xmm10,DWORD PTR [rsi+rcx*1+0x18]
punpcklbw xmm10,xmm6
punpcklwd xmm10,xmm6
cvtdq2ps xmm10,xmm10
mulps  xmm10,xmm9
addps  xmm7,xmm10
movups xmm9,XMMWORD PTR [rdi+rcx*4+0x70]
movd   xmm10,DWORD PTR [rsi+rcx*1+0x1c]
punpcklbw xmm10,xmm6
punpcklwd xmm10,xmm6
cvtdq2ps xmm10,xmm10
mulps  xmm10,xmm9
addps  xmm4,xmm10
add    rcx,0x20
add    rax,0x40
cmp    rax,rdx
jbe    1002610 <sm_dot_f32u8+0x80>
addps  xmm5,xmm8
addps  xmm1,xmm7
addps  xmm0,xmm4
addps  xmm0,xmm5
mov    rax,rcx
or     rax,0x4
cmp    rax,rdx
jbe    10025b8 <sm_dot_f32u8+0x28>
mov    rax,rcx
addps  xmm2,xmm3
addps  xmm1,xmm2
addps  xmm0,xmm1
movaps xmm1,xmm0
unpckhpd xmm1,xmm0
addps  xmm1,xmm0
movaps xmm0,xmm1
shufps xmm0,xmm1,0x55
addss  xmm0,xmm1
mov    rcx,rax
sub    rcx,rdx
jae    100281f <sm_dot_f32u8+0x28f>
mov    r8d,edx
sub    r8d,eax
and    r8d,0x3
je     10027b0 <sm_dot_f32u8+0x220>
movzx  r9d,BYTE PTR [rsi+rax*1]
xorps  xmm1,xmm1
cvtsi2ss xmm1,r9d
mulss  xmm1,DWORD PTR [rdi+rax*4]
addss  xmm0,xmm1
add    rax,0x1
add    r8,0xffffffffffffffff
jne    1002790 <sm_dot_f32u8+0x200>
cmp    rcx,0xfffffffffffffffc
ja     100281f <sm_dot_f32u8+0x28f>
cs nop WORD PTR [rax+rax*1+0x0]
movzx  ecx,BYTE PTR [rsi+rax*1]
xorps  xmm1,xmm1
cvtsi2ss xmm1,ecx
mulss  xmm1,DWORD PTR [rdi+rax*4]
addss  xmm1,xmm0
movzx  ecx,BYTE PTR [rsi+rax*1+0x1]
xorps  xmm2,xmm2
cvtsi2ss xmm2,ecx
movzx  ecx,BYTE PTR [rsi+rax*1+0x2]
xorps  xmm3,xmm3
cvtsi2ss xmm3,ecx
mulss  xmm2,DWORD PTR [rdi+rax*4+0x4]
mulss  xmm3,DWORD PTR [rdi+rax*4+0x8]
movzx  ecx,BYTE PTR [rsi+rax*1+0x3]
xorps  xmm0,xmm0
cvtsi2ss xmm0,ecx
addss  xmm3,xmm2
mulss  xmm0,DWORD PTR [rdi+rax*4+0xc]
addss  xmm3,xmm1
addss  xmm0,xmm3
add    rax,0x4
cmp    rdx,rax
jne    10027c0 <sm_dot_f32u8+0x230>
pop    rbp
ret
cs nop WORD PTR [rax+rax*1+0x0]
nop    DWORD PTR [rax+rax*1+0x0]
