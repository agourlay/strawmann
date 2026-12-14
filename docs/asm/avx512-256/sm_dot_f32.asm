push   rbp
mov    rbp,rsp
mov    rcx,rdx
mov    rdx,rsi
mov    rsi,rcx
pop    rbp
jmp    1003340 <dist.dot_f32.Dot(8,8).call>
data16 data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
data16 data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
data16 data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
nop    DWORD PTR [rax]

<dist.dot_f32.Dot(8,8).call>:
push   rbp
mov    rbp,rsp
cmp    rsi,0x40
jae    1003371 <dist.dot_f32.Dot(8,8).call+0x31>
vxorps xmm2,xmm2,xmm2
xor    ecx,ecx
vxorps xmm1,xmm1,xmm1
vxorps xmm3,xmm3,xmm3
vxorps xmm0,xmm0,xmm0
mov    rax,rcx
or     rax,0x8
cmp    rax,rsi
jbe    1003460 <dist.dot_f32.Dot(8,8).call+0x120>
jmp    100344e <dist.dot_f32.Dot(8,8).call+0x10e>
vxorps xmm0,xmm0,xmm0
xor    ecx,ecx
vxorps xmm2,xmm2,xmm2
vxorps xmm3,xmm3,xmm3
vxorps xmm4,xmm4,xmm4
vxorps xmm5,xmm5,xmm5
vxorps xmm6,xmm6,xmm6
vxorps xmm1,xmm1,xmm1
vxorps xmm7,xmm7,xmm7
data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
mov    rax,rcx
vmovups ymm8,YMMWORD PTR [rdi+rcx*4]
vmovups ymm9,YMMWORD PTR [rdi+rcx*4+0x20]
vmovups ymm10,YMMWORD PTR [rdi+rcx*4+0x40]
vmovups ymm11,YMMWORD PTR [rdi+rcx*4+0x60]
vfmadd231ps ymm0,ymm8,YMMWORD PTR [rdx+rcx*4]
vfmadd231ps ymm4,ymm9,YMMWORD PTR [rdx+rcx*4+0x20]
vfmadd231ps ymm5,ymm10,YMMWORD PTR [rdx+rcx*4+0x40]
vfmadd231ps ymm6,ymm11,YMMWORD PTR [rdx+rcx*4+0x60]
vmovups ymm8,YMMWORD PTR [rdi+rcx*4+0x80]
vfmadd231ps ymm1,ymm8,YMMWORD PTR [rdx+rcx*4+0x80]
vmovups ymm8,YMMWORD PTR [rdi+rcx*4+0xa0]
vfmadd231ps ymm7,ymm8,YMMWORD PTR [rdx+rcx*4+0xa0]
vmovups ymm8,YMMWORD PTR [rdi+rcx*4+0xc0]
vfmadd231ps ymm3,ymm8,YMMWORD PTR [rdx+rcx*4+0xc0]
vmovups ymm8,YMMWORD PTR [rdi+rcx*4+0xe0]
vfmadd231ps ymm2,ymm8,YMMWORD PTR [rdx+rcx*4+0xe0]
add    rcx,0x40
sub    rax,0xffffffffffffff80
cmp    rax,rsi
jbe    10033a0 <dist.dot_f32.Dot(8,8).call+0x60>
vaddps ymm4,ymm7,ymm4
vaddps ymm3,ymm5,ymm3
vaddps ymm2,ymm6,ymm2
vaddps ymm2,ymm4,ymm2
mov    rax,rcx
or     rax,0x8
cmp    rax,rsi
jbe    1003460 <dist.dot_f32.Dot(8,8).call+0x120>
mov    rax,rcx
jmp    100347b <dist.dot_f32.Dot(8,8).call+0x13b>
data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
vmovups ymm4,YMMWORD PTR [rdi+rcx*4]
vfmadd231ps ymm0,ymm4,YMMWORD PTR [rdx+rcx*4]
lea    rax,[rcx+0x8]
add    rcx,0x10
cmp    rcx,rsi
mov    rcx,rax
jbe    1003460 <dist.dot_f32.Dot(8,8).call+0x120>
vaddps ymm0,ymm1,ymm0
vaddps ymm0,ymm3,ymm0
vaddps ymm0,ymm2,ymm0
vextractf128 xmm1,ymm0,0x1
vaddps xmm0,xmm0,xmm1
vshufpd xmm1,xmm0,xmm0,0x1
vaddps xmm0,xmm0,xmm1
vmovshdup xmm1,xmm0
vaddss xmm0,xmm0,xmm1
mov    rcx,rax
sub    rcx,rsi
jae    100354f <dist.dot_f32.Dot(8,8).call+0x20f>
mov    r8d,esi
sub    r8d,eax
and    r8d,0x7
je     10034d3 <dist.dot_f32.Dot(8,8).call+0x193>
nop    WORD PTR [rax+rax*1+0x0]
vmovss xmm1,DWORD PTR [rdx+rax*4]
vfmadd231ss xmm0,xmm1,DWORD PTR [rdi+rax*4]
inc    rax
dec    r8
jne    10034c0 <dist.dot_f32.Dot(8,8).call+0x180>
cmp    rcx,0xfffffffffffffff8
ja     100354f <dist.dot_f32.Dot(8,8).call+0x20f>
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
jne    10034e0 <dist.dot_f32.Dot(8,8).call+0x1a0>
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
