push   rbp
mov    rbp,rsp
mov    rcx,rdx
mov    rdx,rsi
mov    rsi,rcx
pop    rbp
jmp    1003640 <dist.dot_f32.Dot(16,8).call>

<dist.dot_f32.Dot(16,8).call>:
push   rbp
mov    rbp,rsp
cmp    rsi,0x80
jae    1003674 <dist.dot_f32.Dot(16,8).call+0x34>
vxorps xmm2,xmm2,xmm2
xor    ecx,ecx
vxorps xmm1,xmm1,xmm1
vxorps xmm3,xmm3,xmm3
vxorps xmm0,xmm0,xmm0
mov    rax,rcx
or     rax,0x10
cmp    rax,rsi
jbe    1003760 <dist.dot_f32.Dot(16,8).call+0x120>
jmp    100375b <dist.dot_f32.Dot(16,8).call+0x11b>
vxorps xmm0,xmm0,xmm0
xor    ecx,ecx
vxorps xmm2,xmm2,xmm2
vxorps xmm3,xmm3,xmm3
vxorps xmm4,xmm4,xmm4
vxorps xmm5,xmm5,xmm5
vxorps xmm6,xmm6,xmm6
vxorps xmm1,xmm1,xmm1
vxorps xmm7,xmm7,xmm7
cs nop WORD PTR [rax+rax*1+0x0]
mov    rax,rcx
vmovups zmm8,ZMMWORD PTR [rdi+rcx*4]
vmovups zmm9,ZMMWORD PTR [rdi+rcx*4+0x40]
vmovups zmm10,ZMMWORD PTR [rdi+rcx*4+0x80]
vmovups zmm11,ZMMWORD PTR [rdi+rcx*4+0xc0]
vfmadd231ps zmm0,zmm8,ZMMWORD PTR [rdx+rcx*4]
vfmadd231ps zmm4,zmm9,ZMMWORD PTR [rdx+rcx*4+0x40]
vfmadd231ps zmm5,zmm10,ZMMWORD PTR [rdx+rcx*4+0x80]
vfmadd231ps zmm6,zmm11,ZMMWORD PTR [rdx+rcx*4+0xc0]
vmovups zmm8,ZMMWORD PTR [rdi+rcx*4+0x100]
vfmadd231ps zmm1,zmm8,ZMMWORD PTR [rdx+rcx*4+0x100]
vmovups zmm8,ZMMWORD PTR [rdi+rcx*4+0x140]
vfmadd231ps zmm7,zmm8,ZMMWORD PTR [rdx+rcx*4+0x140]
vmovups zmm8,ZMMWORD PTR [rdi+rcx*4+0x180]
vfmadd231ps zmm3,zmm8,ZMMWORD PTR [rdx+rcx*4+0x180]
vmovups zmm8,ZMMWORD PTR [rdi+rcx*4+0x1c0]
vfmadd231ps zmm2,zmm8,ZMMWORD PTR [rdx+rcx*4+0x1c0]
add    rcx,0x80
add    rax,0x100
cmp    rax,rsi
jbe    10036a0 <dist.dot_f32.Dot(16,8).call+0x60>
vaddps zmm4,zmm7,zmm4
vaddps zmm3,zmm5,zmm3
vaddps zmm2,zmm6,zmm2
vaddps zmm2,zmm4,zmm2
mov    rax,rcx
or     rax,0x10
cmp    rax,rsi
jbe    1003760 <dist.dot_f32.Dot(16,8).call+0x120>
mov    rax,rcx
jmp    100377e <dist.dot_f32.Dot(16,8).call+0x13e>
vmovups zmm4,ZMMWORD PTR [rdi+rcx*4]
vfmadd231ps zmm0,zmm4,ZMMWORD PTR [rdx+rcx*4]
lea    rax,[rcx+0x10]
add    rcx,0x20
cmp    rcx,rsi
mov    rcx,rax
jbe    1003760 <dist.dot_f32.Dot(16,8).call+0x120>
vaddps zmm0,zmm1,zmm0
vaddps zmm0,zmm3,zmm0
vaddps zmm0,zmm2,zmm0
vextractf64x4 ymm1,zmm0,0x1
vaddps zmm0,zmm0,zmm1
vextractf128 xmm1,ymm0,0x1
vaddps xmm0,xmm0,xmm1
vshufpd xmm1,xmm0,xmm0,0x1
vaddps xmm0,xmm0,xmm1
vmovshdup xmm1,xmm0
vaddss xmm0,xmm0,xmm1
mov    rcx,rax
sub    rcx,rsi
jae    100385f <dist.dot_f32.Dot(16,8).call+0x21f>
mov    r8d,esi
sub    r8d,eax
and    r8d,0x7
je     10037e3 <dist.dot_f32.Dot(16,8).call+0x1a3>
vmovss xmm1,DWORD PTR [rdx+rax*4]
vfmadd231ss xmm0,xmm1,DWORD PTR [rdi+rax*4]
inc    rax
dec    r8
jne    10037d0 <dist.dot_f32.Dot(16,8).call+0x190>
cmp    rcx,0xfffffffffffffff8
ja     100385f <dist.dot_f32.Dot(16,8).call+0x21f>
nop    DWORD PTR [rax+0x0]
vmovss xmm1,DWORD PTR [rdx+rax*4]
vmovss xmm2,DWORD PTR [rdx+rax*4+0x4]
vfmadd132ss xmm1,xmm0,DWORD PTR [rdi+rax*4]
vfmadd231ss xmm1,xmm2,DWORD PTR [rdi+rax*4+0x4]
vmovss xmm0,DWORD PTR [rdx+rax*4+0x8]
vfmadd132ss xmm0,xmm1,DWORD PTR [rdi+rax*4+0x8]
vmovss xmm1,DWORD PTR [rdx+rax*4+0xc]
vfmadd132ss xmm1,xmm0,DWORD PTR [rdi+rax*4+0xc]
vmovss xmm0,DWORD PTR [rdx+rax*4+0x10]
vfmadd132ss xmm0,xmm1,DWORD PTR [rdi+rax*4+0x10]
vmovss xmm1,DWORD PTR [rdx+rax*4+0x14]
vfmadd132ss xmm1,xmm0,DWORD PTR [rdi+rax*4+0x14]
vmovss xmm2,DWORD PTR [rdx+rax*4+0x18]
vfmadd132ss xmm2,xmm1,DWORD PTR [rdi+rax*4+0x18]
vmovss xmm0,DWORD PTR [rdx+rax*4+0x1c]
vfmadd132ss xmm0,xmm2,DWORD PTR [rdi+rax*4+0x1c]
add    rax,0x8
cmp    rsi,rax
jne    10037f0 <dist.dot_f32.Dot(16,8).call+0x1b0>
pop    rbp
vzeroupper
ret
int3
int3
int3
int3
int3
int3
int3
int3
int3
int3
int3
int3
