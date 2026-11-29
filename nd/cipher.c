#include <stdint.h>
#include <stddef.h>

static const uint8_t S[16] = {1,10,4,12,6,15,3,9,2,13,11,7,5,0,8,14};
static uint64_t table[16][16];
static int ready;
static unsigned perm(unsigned b) {
    unsigned j=b/4, k=b%4;
    return 4*(j/4+4*((k+4-j%4)%4))+k;
}
static void init(void) {
    if (ready) return;
    for (unsigned j=0;j<16;j++) for(unsigned x=0;x<16;x++) {
        uint64_t v=0;
        for(unsigned k=0;k<4;k++) if ((S[x]>>k)&1) v |= UINT64_C(1)<<perm(4*j+k);
        table[j][x]=v;
    }
    ready=1;
}
static uint16_t ror(uint16_t x,unsigned s) {return (uint16_t)((x>>s)|(x<<(16-s)));}
static uint16_t rol(uint16_t x,unsigned s) {return ror(x,16-s);}
static uint64_t gift_round(uint64_t x,uint64_t rk) {
    uint64_t y=0;
    for(unsigned j=0;j<16;j++) y |= table[j][(x>>(4*j))&15];
    return y^rk;
}
static uint32_t speck_round(uint32_t x,uint16_t k) {
    uint16_t a=x>>16,b=x;
    a=(uint16_t)(ror(a,7)+b)^k; b=rol(b,2)^a;
    return ((uint32_t)a<<16)|b;
}
void encrypt_pairs(int gift,int rounds,size_t n,const uint64_t *p0,const uint64_t *p1,
                   const uint16_t *keys,uint64_t *c0,uint64_t *c1) {
    init();
    for(size_t i=0;i<n;i++) {
        uint64_t a=p0[i],b=p1[i];
        if(gift) {
            uint16_t k[8]; for(int j=0;j<8;j++) k[j]=keys[8*i+j];
            unsigned rc=0;
            for(int r=0;r<rounds;r++) {
                rc=((rc<<1)&63)|(((rc>>5)^(rc>>4)^1)&1);
                uint64_t rk=UINT64_C(1)<<63;
                for(unsigned j=0;j<16;j++) rk |= ((uint64_t)((k[0]>>j)&1)<<(4*j))|((uint64_t)((k[1]>>j)&1)<<(4*j+1));
                for(unsigned j=0;j<6;j++) rk |= (uint64_t)((rc>>j)&1)<<(4*j+3);
                a=gift_round(a,rk); b=gift_round(b,rk);
                uint16_t v=ror(k[0],12),u=ror(k[1],2);
                for(int j=0;j<6;j++) k[j]=k[j+2];
                k[6]=v;k[7]=u;
            }
        } else {
            uint16_t k=keys[4*i],l[3]={keys[4*i+1],keys[4*i+2],keys[4*i+3]};
            for(int r=0;r<rounds;r++) {
                a=speck_round(a,k);b=speck_round(b,k);
                uint16_t v=(uint16_t)(ror(l[r%3],7)+k)^r;
                l[r%3]=v;k=rol(k,2)^v;
            }
        }
        c0[i]=a;c1[i]=b;
    }
}
