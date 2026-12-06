// CPU intrinsics for the shader extracted by run.py. The ray and radiance
// adapters below represent public, analytic scenes; the GGX integral is shared.
#include <algorithm>
#include <cmath>
#include <cstdio>
using uint = unsigned;
using float2 = float __attribute__((ext_vector_type(2)));
using float3 = float __attribute__((ext_vector_type(3)));
using uint2 = uint __attribute__((ext_vector_type(2)));
float3 make3(float2 a, float b) { return {a.x,a.y,b}; }
float3 make3(float x, float y, float z) { return {x,y,z}; }
float3 make3(float x) { return {x,x,x}; }
float2 make2(float x, float y) { return {x,y}; }
#define float2(...) make2(__VA_ARGS__)
#define float3(...) make3(__VA_ARGS__)
#define M_2PI 6.283185307179586f
#define reversebits __builtin_bitreverse32
#define SKY_UNIT_VISIBILITY 0
using std::max; using std::cos; using std::sin; using std::pow; using std::sqrt; using std::isfinite;
float dot(float3 a, float3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
float length(float3 a) { return sqrt(dot(a,a)); }
float3 normalize(float3 a) { return a/length(a); }
float3 reflect(float3 v,float3 h) { return v-2.f*dot(v,h)*h; }
float2 frac(float2 v) { return {v.x-floorf(v.x),v.y-floorf(v.y)}; }
float saturate(float x) { return std::clamp(x,0.f,1.f); }
float3 lerp(float3 a,float3 b,float t) { return a+(b-a)*t; }

enum Coverage { Open, Half, Closed };
Coverage coverage;
float3 wall;
bool blackChannel = false;
float3 sampleSkyDirection(float3 l) {
    // Mip zero of a 16x16 linear cube with a bright +Z texel (11,6).
    float cap = 0.f;
    if (l.z>0 && std::abs(l.x)<=l.z && std::abs(l.y)<=l.z) {
        float x=(l.x/l.z+1)*8-.5f, y=(1-l.y/l.z)*8-.5f;
        cap=256.f*max(0.f,1.f-std::abs(x-11))*max(0.f,1.f-std::abs(y-6));
    }
    return {1.f,1.f+cap,blackChannel ? 0.f : cap};
}
struct TriangleHit {};
float3 computeRayOrigin(float3 p,float3) { return p; }
float3 skyPathTransmittance(float3,float3 direction,bool&,TriangleHit&,float3&) {
    return float3(coverage == Open || (coverage == Half && dot(direction,wall)>0.f) ? 1.f : 0.f);
}
#include "production.inc"

SkyIntegral evaluate(float p,uint angle,uint rotation,uint n,uint pixel,uint seed) {
    float turn=rotation*M_2PI/32, th=angle*M_2PI/360;
    wall=float3(cosf(turn),sinf(turn),0.f);
    float3 view={-sin(th)*sin(turn),sin(th)*cos(turn),cos(th)};
    float2 shift=skySampleShift((uint2){pixel,0},seed,0,0,0,0);
    return sampledSkyGGX(float3(0),float3(0,0,1),float3(0,0,1),float3(1,0,0),float3(0,1,0),
                         view,float2(p*p,p*p),float3(.04f),1.f,n,shift);
}

// Align the anisotropy axes and view with the symmetry plane of a half roof.
float anisotropicHalfError() {
    float worst = 0.f;
    coverage = Half;
    for (float p : {.3f,.4f,.5f,.6f}) for (uint angle : {0u,45u}) for (uint k=0;k<32;++k) {
        const float turn=k*M_2PI/32, theta=angle*M_2PI/360;
        const float3 T={cosf(turn),sinf(turn),0.f}, B={-sinf(turn),cosf(turn),0.f}, N={0.f,0.f,1.f};
        wall=T;
        const float2 shift=skySampleShift((uint2){0,0},0,1,0,0,0);
        const auto s=sampledSkyGGX(float3(0),N,N,T,B,cosf(theta)*N+sinf(theta)*B,
                                   float2(2*p*p,p*p/2),float3(.04f),1.f,64,shift);
        worst=std::max(worst,std::abs(s.visibility.x-.5f));
        if (s.clampEvents || s.nonfiniteValues) return 1.f;
    }
    return worst;
}

int main(int argc,char**) {
    if (argc==1) {
        blackChannel=true;
        const float anisoError=anisotropicHalfError();
        fprintf(stderr,"Aligned anisotropic half maximum error %.9f\n",anisoError);
        if (!(anisoError <= .04f)) return 1;
        for(uint n : {4u,16u,64u,256u}) for(float p : {.3f,.4f,.5f,.6f}) for(uint angle : {0u,45u})
            for(uint k=0;k<32;++k) for(auto c : {Open,Half,Closed}) {
                coverage=c;
                const auto s=evaluate(p,angle,k,n,0,0);
                if (s.zeroDenominators!=1 || s.visibility.z!=0 || s.clampEvents || s.nonfiniteValues) return 1;
                printf("%u %.1f %u %u %d %.10g\n",n,p,angle,k,c,s.visibility.x);
            }
        return 0;
    }
    coverage=Half;
    for(uint pixel=0;pixel<16;++pixel) {
        float p=.3f+.1f*(pixel%4);
        uint angle=(pixel/4%2)*45;
        for(uint batch=0;batch<32;++batch) {
            double a[3]={}, b[3]={}, ratio[3]={};
            uint zero[3]={}, clamps=0, nonfinite=0;
            for(uint j=0;j<128;++j) {
                const auto s=evaluate(p,angle,2*pixel,64,pixel,batch*128+j);
                clamps+=s.clampEvents;
                nonfinite+=s.nonfiniteValues;
                for(uint c=0;c<3;c++) {
                    a[c]+=s.numerator[c]/64; b[c]+=s.denominator[c]/64;
                    ratio[c]+=s.visibility[c]; zero[c]+=s.denominator[c]==0.f;
                }
            }
            for(uint c=0;c<3;c++)
                printf("%u %u %u %.14g %.14g %.14g %u %u %u\n",pixel,batch,c,a[c]/128,b[c]/128,ratio[c]/128,zero[c],clamps,nonfinite);
        }
    }
}
