push   rbp
mov    rbp,rsp
cmp    rdx,0x40
jae    1002e37 <sm_manhattan_f32+0x67>
vxorps xmm2,xmm2,xmm2
xor    ecx,ecx
vxorps xmm1,xmm1,xmm1
vxorps xmm3,xmm3,xmm3
vxorps xmm0,xmm0,xmm0
mov    rax,rcx
or     rax,0x8
cmp    rax,rdx
ja     1002f5b <sm_manhattan_f32+0x18b>
vbroadcastss ymm4,DWORD PTR [rip+0xffffffffffffd443]        # 1000248 <__init_array_end+0x248>
data16 cs nop WORD PTR [rax+rax*1+0x0]
vmovups ymm5,YMMWORD PTR [rdi+rcx*4]
vsubps ymm5,ymm5,YMMWORD PTR [rsi+rcx*4]
vandps ymm5,ymm5,ymm4
vaddps ymm0,ymm5,ymm0
lea    rax,[rcx+0x8]
add    rcx,0x10
cmp    rcx,rdx
mov    rcx,rax
jbe    1002e10 <sm_manhattan_f32+0x40>
jmp    1002f5e <sm_manhattan_f32+0x18e>
vxorps xmm0,xmm0,xmm0
xor    ecx,ecx
vbroadcastss ymm3,DWORD PTR [rip+0xffffffffffffd402]        # 1000248 <__init_array_end+0x248>
vxorps xmm2,xmm2,xmm2
vxorps xmm4,xmm4,xmm4
vxorps xmm5,xmm5,xmm5
vxorps xmm6,xmm6,xmm6
vxorps xmm7,xmm7,xmm7
vxorps xmm1,xmm1,xmm1
vxorps xmm8,xmm8,xmm8
data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
mov    rax,rcx
vmovups ymm9,YMMWORD PTR [rdi+rcx*4]
vmovups ymm10,YMMWORD PTR [rdi+rcx*4+0x20]
vmovups ymm11,YMMWORD PTR [rdi+rcx*4+0x40]
vmovups ymm12,YMMWORD PTR [rdi+rcx*4+0x60]
vsubps ymm9,ymm9,YMMWORD PTR [rsi+rcx*4]
vandps ymm9,ymm9,ymm3
vaddps ymm0,ymm9,ymm0
vsubps ymm9,ymm10,YMMWORD PTR [rsi+rcx*4+0x20]
vandps ymm9,ymm9,ymm3
vaddps ymm5,ymm9,ymm5
vsubps ymm9,ymm11,YMMWORD PTR [rsi+rcx*4+0x40]
vandps ymm9,ymm9,ymm3
vsubps ymm10,ymm12,YMMWORD PTR [rsi+rcx*4+0x60]
vaddps ymm6,ymm9,ymm6
vandps ymm9,ymm10,ymm3
vmovups ymm10,YMMWORD PTR [rdi+rcx*4+0x80]
vsubps ymm10,ymm10,YMMWORD PTR [rsi+rcx*4+0x80]
vaddps ymm7,ymm9,ymm7
vandps ymm9,ymm10,ymm3
vmovups ymm10,YMMWORD PTR [rdi+rcx*4+0xa0]
vsubps ymm10,ymm10,YMMWORD PTR [rsi+rcx*4+0xa0]
vaddps ymm1,ymm9,ymm1
vandps ymm9,ymm10,ymm3
vmovups ymm10,YMMWORD PTR [rdi+rcx*4+0xc0]
vsubps ymm10,ymm10,YMMWORD PTR [rsi+rcx*4+0xc0]
vaddps ymm8,ymm9,ymm8
vandps ymm9,ymm10,ymm3
vmovups ymm10,YMMWORD PTR [rdi+rcx*4+0xe0]
vsubps ymm10,ymm10,YMMWORD PTR [rsi+rcx*4+0xe0]
vaddps ymm4,ymm9,ymm4
vandps ymm9,ymm10,ymm3
vaddps ymm2,ymm9,ymm2
add    rcx,0x40
sub    rax,0xffffffffffffff80
cmp    rax,rdx
jbe    1002e70 <sm_manhattan_f32+0xa0>
vaddps ymm5,ymm8,ymm5
vaddps ymm3,ymm6,ymm4
vaddps ymm2,ymm7,ymm2
vaddps ymm2,ymm5,ymm2
mov    rax,rcx
or     rax,0x8
cmp    rax,rdx
jbe    1002dfc <sm_manhattan_f32+0x2c>
mov    rax,rcx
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
sub    rcx,rdx
jae    1003037 <sm_manhattan_f32+0x267>
mov    r8d,edx
sub    r8d,eax
and    r8d,0x3
je     1002fca <sm_manhattan_f32+0x1fa>
vbroadcastss xmm1,DWORD PTR [rip+0xffffffffffffd2a2]        # 1000248 <__init_array_end+0x248>
cs nop WORD PTR [rax+rax*1+0x0]
vmovss xmm2,DWORD PTR [rdi+rax*4]
vsubss xmm2,xmm2,DWORD PTR [rsi+rax*4]
vandps xmm2,xmm2,xmm1
vaddss xmm0,xmm2,xmm0
inc    rax
dec    r8
jne    1002fb0 <sm_manhattan_f32+0x1e0>
cmp    rcx,0xfffffffffffffffc
ja     1003037 <sm_manhattan_f32+0x267>
vbroadcastss xmm1,DWORD PTR [rip+0xffffffffffffd26f]        # 1000248 <__init_array_end+0x248>
nop    DWORD PTR [rax+0x0]
vmovss xmm2,DWORD PTR [rdi+rax*4]
vmovss xmm3,DWORD PTR [rdi+rax*4+0x4]
vsubss xmm2,xmm2,DWORD PTR [rsi+rax*4]
vandps xmm2,xmm2,xmm1
vaddss xmm0,xmm2,xmm0
vsubss xmm2,xmm3,DWORD PTR [rsi+rax*4+0x4]
vmovss xmm3,DWORD PTR [rdi+rax*4+0x8]
vsubss xmm3,xmm3,DWORD PTR [rsi+rax*4+0x8]
vandps xmm2,xmm2,xmm1
vandps xmm3,xmm3,xmm1
vaddss xmm2,xmm3,xmm2
vaddss xmm0,xmm2,xmm0
vmovss xmm2,DWORD PTR [rdi+rax*4+0xc]
vsubss xmm2,xmm2,DWORD PTR [rsi+rax*4+0xc]
vandps xmm2,xmm2,xmm1
vaddss xmm0,xmm2,xmm0
add    rax,0x4
cmp    rdx,rax
jne    1002fe0 <sm_manhattan_f32+0x210>
vxorps xmm0,xmm0,DWORD BCST [rip+0xffffffffffffd203]        # 1000244 <__init_array_end+0x244>
pop    rbp
vzeroupper
ret
cs nop WORD PTR [rax+rax*1+0x0]
