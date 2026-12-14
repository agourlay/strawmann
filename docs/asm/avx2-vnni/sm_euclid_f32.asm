push   rbp
mov    rbp,rsp
mov    rcx,rdx
mov    rdx,rsi
mov    rsi,rcx
pop    rbp
jmp    1003140 <dist.l2_f32.Euclid(8,8).call>
data16 data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
data16 data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
xchg   ax,ax

<dist.l2_f32.Euclid(8,8).call>:
push   rbp
mov    rbp,rsp
cmp    rsi,0x40
jae    1003171 <dist.l2_f32.Euclid(8,8).call+0x31>
vxorps xmm2,xmm2,xmm2
xor    ecx,ecx
vxorps xmm1,xmm1,xmm1
vxorps xmm3,xmm3,xmm3
vxorps xmm0,xmm0,xmm0
mov    rax,rcx
or     rax,0x8
cmp    rax,rsi
jbe    1003280 <dist.l2_f32.Euclid(8,8).call+0x140>
jmp    100326e <dist.l2_f32.Euclid(8,8).call+0x12e>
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
vsubps ymm8,ymm8,YMMWORD PTR [rdx+rcx*4]
vfmadd231ps ymm0,ymm8,ymm8
vsubps ymm8,ymm9,YMMWORD PTR [rdx+rcx*4+0x20]
vsubps ymm9,ymm10,YMMWORD PTR [rdx+rcx*4+0x40]
vfmadd231ps ymm4,ymm8,ymm8
vfmadd231ps ymm5,ymm9,ymm9
vsubps ymm8,ymm11,YMMWORD PTR [rdx+rcx*4+0x60]
vfmadd231ps ymm6,ymm8,ymm8
vmovups ymm8,YMMWORD PTR [rdi+rcx*4+0x80]
vsubps ymm8,ymm8,YMMWORD PTR [rdx+rcx*4+0x80]
vfmadd231ps ymm1,ymm8,ymm8
vmovups ymm8,YMMWORD PTR [rdi+rcx*4+0xa0]
vsubps ymm8,ymm8,YMMWORD PTR [rdx+rcx*4+0xa0]
vfmadd231ps ymm7,ymm8,ymm8
vmovups ymm8,YMMWORD PTR [rdi+rcx*4+0xc0]
vsubps ymm8,ymm8,YMMWORD PTR [rdx+rcx*4+0xc0]
vfmadd231ps ymm3,ymm8,ymm8
vmovups ymm8,YMMWORD PTR [rdi+rcx*4+0xe0]
vsubps ymm8,ymm8,YMMWORD PTR [rdx+rcx*4+0xe0]
vfmadd231ps ymm2,ymm8,ymm8
add    rcx,0x40
sub    rax,0xffffffffffffff80
cmp    rax,rsi
jbe    10031a0 <dist.l2_f32.Euclid(8,8).call+0x60>
vaddps ymm4,ymm7,ymm4
vaddps ymm3,ymm5,ymm3
vaddps ymm2,ymm6,ymm2
vaddps ymm2,ymm4,ymm2
mov    rax,rcx
or     rax,0x8
cmp    rax,rsi
jbe    1003280 <dist.l2_f32.Euclid(8,8).call+0x140>
mov    rax,rcx
jmp    100329f <dist.l2_f32.Euclid(8,8).call+0x15f>
data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
vmovups ymm4,YMMWORD PTR [rdi+rcx*4]
vsubps ymm4,ymm4,YMMWORD PTR [rdx+rcx*4]
vfmadd231ps ymm0,ymm4,ymm4
lea    rax,[rcx+0x8]
add    rcx,0x10
cmp    rcx,rsi
mov    rcx,rax
jbe    1003280 <dist.l2_f32.Euclid(8,8).call+0x140>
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
jae    10033a3 <dist.l2_f32.Euclid(8,8).call+0x263>
mov    r8d,esi
sub    r8d,eax
and    r8d,0x7
je     10032f7 <dist.l2_f32.Euclid(8,8).call+0x1b7>
xchg   ax,ax
vmovss xmm1,DWORD PTR [rdi+rax*4]
vsubss xmm1,xmm1,DWORD PTR [rdx+rax*4]
vfmadd231ss xmm0,xmm1,xmm1
inc    rax
dec    r8
jne    10032e0 <dist.l2_f32.Euclid(8,8).call+0x1a0>
cmp    rcx,0xfffffffffffffff8
ja     10033a3 <dist.l2_f32.Euclid(8,8).call+0x263>
data16 data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
vmovss xmm1,DWORD PTR [rdi+rax*4]
vmovss xmm2,DWORD PTR [rdi+rax*4+0x4]
vsubss xmm1,xmm1,DWORD PTR [rdx+rax*4]
vsubss xmm2,xmm2,DWORD PTR [rdx+rax*4+0x4]
vfmadd213ss xmm1,xmm1,xmm0
vmovss xmm0,DWORD PTR [rdi+rax*4+0x8]
vsubss xmm0,xmm0,DWORD PTR [rdx+rax*4+0x8]
vfmadd213ss xmm2,xmm2,xmm1
vmovss xmm1,DWORD PTR [rdi+rax*4+0xc]
vsubss xmm1,xmm1,DWORD PTR [rdx+rax*4+0xc]
vfmadd213ss xmm0,xmm0,xmm2
vmovss xmm2,DWORD PTR [rdi+rax*4+0x10]
vsubss xmm2,xmm2,DWORD PTR [rdx+rax*4+0x10]
vfmadd213ss xmm1,xmm1,xmm0
vmovss xmm0,DWORD PTR [rdi+rax*4+0x14]
vsubss xmm3,xmm0,DWORD PTR [rdx+rax*4+0x14]
vfmadd213ss xmm2,xmm2,xmm1
vmovss xmm0,DWORD PTR [rdi+rax*4+0x18]
vsubss xmm1,xmm0,DWORD PTR [rdx+rax*4+0x18]
vfmadd213ss xmm3,xmm3,xmm2
vmovss xmm0,DWORD PTR [rdi+rax*4+0x1c]
vsubss xmm0,xmm0,DWORD PTR [rdx+rax*4+0x1c]
vfmadd213ss xmm1,xmm1,xmm3
vfmadd213ss xmm0,xmm0,xmm1
add    rax,0x8
cmp    rsi,rax
jne    1003310 <dist.l2_f32.Euclid(8,8).call+0x1d0>
vbroadcastss xmm1,DWORD PTR [rip+0xffffffffffffce98]        # 1000244 <__init_array_end+0x244>
vxorps xmm0,xmm0,xmm1
pop    rbp
vzeroupper
ret
data16 cs nop WORD PTR [rax+rax*1+0x0]
