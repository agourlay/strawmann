push   rbp
mov    rbp,rsp
cmp    rdx,0x20
jae    1003256 <sm_manhattan_f32+0x56>
xorps  xmm0,xmm0
xor    eax,eax
xorps  xmm3,xmm3
xorps  xmm2,xmm2
xorps  xmm1,xmm1
mov    rcx,rax
or     rcx,0x4
cmp    rcx,rdx
ja     100336f <sm_manhattan_f32+0x16f>
movaps xmm4,XMMWORD PTR [rip+0xffffffffffffd061]        # 1000290 <__anon_4730+0x20>
nop
movups xmm5,XMMWORD PTR [rdi+rax*4]
movups xmm6,XMMWORD PTR [rsi+rax*4]
subps  xmm5,xmm6
andps  xmm5,xmm4
addps  xmm1,xmm5
lea    rcx,[rax+0x4]
add    rax,0x8
cmp    rax,rdx
mov    rax,rcx
jbe    1003230 <sm_manhattan_f32+0x30>
jmp    1003372 <sm_manhattan_f32+0x172>
xorps  xmm1,xmm1
xor    eax,eax
movaps xmm7,XMMWORD PTR [rip+0xffffffffffffd02e]        # 1000290 <__anon_4730+0x20>
xorps  xmm4,xmm4
xorps  xmm6,xmm6
xorps  xmm5,xmm5
xorps  xmm2,xmm2
xorps  xmm0,xmm0
xorps  xmm3,xmm3
xorps  xmm8,xmm8
nop    DWORD PTR [rax+rax*1+0x0]
mov    rcx,rax
movups xmm9,XMMWORD PTR [rdi+rax*4]
movups xmm10,XMMWORD PTR [rdi+rax*4+0x10]
movups xmm11,XMMWORD PTR [rdi+rax*4+0x20]
movups xmm12,XMMWORD PTR [rdi+rax*4+0x30]
movups xmm13,XMMWORD PTR [rsi+rax*4]
subps  xmm9,xmm13
movups xmm13,XMMWORD PTR [rsi+rax*4+0x10]
subps  xmm10,xmm13
movups xmm13,XMMWORD PTR [rsi+rax*4+0x20]
subps  xmm11,xmm13
movups xmm13,XMMWORD PTR [rsi+rax*4+0x30]
subps  xmm12,xmm13
andps  xmm9,xmm7
addps  xmm1,xmm9
andps  xmm10,xmm7
addps  xmm5,xmm10
andps  xmm11,xmm7
addps  xmm2,xmm11
andps  xmm12,xmm7
addps  xmm0,xmm12
movups xmm9,XMMWORD PTR [rdi+rax*4+0x40]
movups xmm10,XMMWORD PTR [rsi+rax*4+0x40]
subps  xmm9,xmm10
andps  xmm9,xmm7
addps  xmm3,xmm9
movups xmm9,XMMWORD PTR [rdi+rax*4+0x50]
movups xmm10,XMMWORD PTR [rsi+rax*4+0x50]
subps  xmm9,xmm10
andps  xmm9,xmm7
addps  xmm8,xmm9
movups xmm9,XMMWORD PTR [rdi+rax*4+0x60]
movups xmm10,XMMWORD PTR [rsi+rax*4+0x60]
subps  xmm9,xmm10
andps  xmm9,xmm7
addps  xmm6,xmm9
movups xmm9,XMMWORD PTR [rdi+rax*4+0x70]
movups xmm10,XMMWORD PTR [rsi+rax*4+0x70]
subps  xmm9,xmm10
andps  xmm9,xmm7
addps  xmm4,xmm9
add    rax,0x20
add    rcx,0x40
cmp    rcx,rdx
jbe    1003280 <sm_manhattan_f32+0x80>
addps  xmm5,xmm8
addps  xmm2,xmm6
addps  xmm0,xmm4
addps  xmm0,xmm5
mov    rcx,rax
or     rcx,0x4
cmp    rcx,rdx
jbe    1003228 <sm_manhattan_f32+0x28>
mov    rcx,rax
addps  xmm3,xmm1
addps  xmm2,xmm3
addps  xmm0,xmm2
movaps xmm2,xmm0
unpckhpd xmm2,xmm0
addps  xmm2,xmm0
movaps xmm1,xmm2
shufps xmm1,xmm2,0x55
addss  xmm1,xmm2
cmp    rdx,rcx
jbe    10033b3 <sm_manhattan_f32+0x1b3>
mov    r8d,edx
sub    r8d,ecx
lea    rax,[rcx+0x1]
test   r8b,0x1
jne    10033bf <sm_manhattan_f32+0x1bf>
cmp    rdx,rax
jne    10033df <sm_manhattan_f32+0x1df>
xorps  xmm0,XMMWORD PTR [rip+0xffffffffffffceef]        # 10002a0 <__anon_4730+0x30>
pop    rbp
ret
movaps xmm0,xmm1
xorps  xmm0,XMMWORD PTR [rip+0xffffffffffffcee3]        # 10002a0 <__anon_4730+0x30>
pop    rbp
ret
movss  xmm0,DWORD PTR [rdi+rcx*4]
subss  xmm0,DWORD PTR [rsi+rcx*4]
andps  xmm0,XMMWORD PTR [rip+0xffffffffffffcec0]        # 1000290 <__anon_4730+0x20>
addss  xmm0,xmm1
movaps xmm1,xmm0
mov    rcx,rax
cmp    rdx,rax
je     10033aa <sm_manhattan_f32+0x1aa>
movaps xmm2,XMMWORD PTR [rip+0xffffffffffffceaa]        # 1000290 <__anon_4730+0x20>
cs nop WORD PTR [rax+rax*1+0x0]
movss  xmm3,DWORD PTR [rdi+rcx*4]
movss  xmm0,DWORD PTR [rdi+rcx*4+0x4]
subss  xmm3,DWORD PTR [rsi+rcx*4]
andps  xmm3,xmm2
addss  xmm3,xmm1
subss  xmm0,DWORD PTR [rsi+rcx*4+0x4]
andps  xmm0,xmm2
addss  xmm0,xmm3
add    rcx,0x2
movaps xmm1,xmm0
cmp    rdx,rcx
jne    10033f0 <sm_manhattan_f32+0x1f0>
jmp    10033aa <sm_manhattan_f32+0x1aa>
cs nop WORD PTR [rax+rax*1+0x0]
nop    DWORD PTR [rax+0x0]
