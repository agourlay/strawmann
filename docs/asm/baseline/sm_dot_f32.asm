push   rbp
mov    rbp,rsp
mov    rcx,rdx
mov    rdx,rsi
mov    rsi,rcx
pop    rbp
jmp    1003680 <dist.dot_f32.Dot(4,8).call>

<dist.dot_f32.Dot(4,8).call>:
push   rbp
mov    rbp,rsp
cmp    rsi,0x20
jae    10036ad <dist.dot_f32.Dot(4,8).call+0x2d>
xorps  xmm0,xmm0
xor    ecx,ecx
xorps  xmm3,xmm3
xorps  xmm2,xmm2
xorps  xmm1,xmm1
mov    rax,rcx
or     rax,0x4
cmp    rax,rsi
jbe    10037a0 <dist.dot_f32.Dot(4,8).call+0x120>
jmp    100379a <dist.dot_f32.Dot(4,8).call+0x11a>
xorps  xmm1,xmm1
xor    ecx,ecx
xorps  xmm4,xmm4
xorps  xmm5,xmm5
xorps  xmm7,xmm7
xorps  xmm2,xmm2
xorps  xmm0,xmm0
xorps  xmm3,xmm3
xorps  xmm6,xmm6
nop    WORD PTR [rax+rax*1+0x0]
mov    rax,rcx
movups xmm8,XMMWORD PTR [rdi+rcx*4]
movups xmm9,XMMWORD PTR [rdi+rcx*4+0x10]
movups xmm10,XMMWORD PTR [rdi+rcx*4+0x20]
movups xmm11,XMMWORD PTR [rdi+rcx*4+0x30]
movups xmm12,XMMWORD PTR [rdx+rcx*4]
mulps  xmm12,xmm8
addps  xmm1,xmm12
movups xmm8,XMMWORD PTR [rdx+rcx*4+0x10]
mulps  xmm8,xmm9
addps  xmm7,xmm8
movups xmm8,XMMWORD PTR [rdx+rcx*4+0x20]
mulps  xmm8,xmm10
addps  xmm2,xmm8
movups xmm8,XMMWORD PTR [rdx+rcx*4+0x30]
mulps  xmm8,xmm11
addps  xmm0,xmm8
movups xmm8,XMMWORD PTR [rdi+rcx*4+0x40]
movups xmm9,XMMWORD PTR [rdx+rcx*4+0x40]
mulps  xmm9,xmm8
addps  xmm3,xmm9
movups xmm8,XMMWORD PTR [rdi+rcx*4+0x50]
movups xmm9,XMMWORD PTR [rdx+rcx*4+0x50]
mulps  xmm9,xmm8
addps  xmm6,xmm9
movups xmm8,XMMWORD PTR [rdi+rcx*4+0x60]
movups xmm9,XMMWORD PTR [rdx+rcx*4+0x60]
mulps  xmm9,xmm8
addps  xmm5,xmm9
movups xmm8,XMMWORD PTR [rdi+rcx*4+0x70]
movups xmm9,XMMWORD PTR [rdx+rcx*4+0x70]
mulps  xmm9,xmm8
addps  xmm4,xmm9
add    rcx,0x20
add    rax,0x40
cmp    rax,rsi
jbe    10036d0 <dist.dot_f32.Dot(4,8).call+0x50>
addps  xmm6,xmm7
addps  xmm2,xmm5
addps  xmm0,xmm4
addps  xmm0,xmm6
mov    rax,rcx
or     rax,0x4
cmp    rax,rsi
jbe    10037a0 <dist.dot_f32.Dot(4,8).call+0x120>
mov    rax,rcx
jmp    10037be <dist.dot_f32.Dot(4,8).call+0x13e>
nop
movups xmm4,XMMWORD PTR [rdi+rcx*4]
movups xmm5,XMMWORD PTR [rdx+rcx*4]
mulps  xmm5,xmm4
addps  xmm1,xmm5
lea    rax,[rcx+0x4]
add    rcx,0x8
cmp    rcx,rsi
mov    rcx,rax
jbe    10037a0 <dist.dot_f32.Dot(4,8).call+0x120>
addps  xmm3,xmm1
addps  xmm2,xmm3
addps  xmm0,xmm2
movaps xmm1,xmm0
unpckhpd xmm1,xmm0
addps  xmm1,xmm0
movaps xmm0,xmm1
shufps xmm0,xmm1,0x55
addss  xmm0,xmm1
mov    rcx,rax
sub    rcx,rsi
jae    1003857 <dist.dot_f32.Dot(4,8).call+0x1d7>
mov    r8d,esi
sub    r8d,eax
and    r8d,0x3
je     1003808 <dist.dot_f32.Dot(4,8).call+0x188>
movss  xmm1,DWORD PTR [rdx+rax*4]
mulss  xmm1,DWORD PTR [rdi+rax*4]
addss  xmm0,xmm1
add    rax,0x1
add    r8,0xffffffffffffffff
jne    10037f0 <dist.dot_f32.Dot(4,8).call+0x170>
cmp    rcx,0xfffffffffffffffc
ja     1003857 <dist.dot_f32.Dot(4,8).call+0x1d7>
xchg   ax,ax
movss  xmm1,DWORD PTR [rdx+rax*4]
movss  xmm2,DWORD PTR [rdx+rax*4+0x4]
mulss  xmm1,DWORD PTR [rdi+rax*4]
mulss  xmm2,DWORD PTR [rdi+rax*4+0x4]
addss  xmm1,xmm0
movss  xmm3,DWORD PTR [rdx+rax*4+0x8]
mulss  xmm3,DWORD PTR [rdi+rax*4+0x8]
addss  xmm3,xmm2
movss  xmm0,DWORD PTR [rdx+rax*4+0xc]
mulss  xmm0,DWORD PTR [rdi+rax*4+0xc]
addss  xmm3,xmm1
addss  xmm0,xmm3
add    rax,0x4
cmp    rsi,rax
jne    1003810 <dist.dot_f32.Dot(4,8).call+0x190>
pop    rbp
ret
int3
int3
int3
int3
int3
int3
int3
