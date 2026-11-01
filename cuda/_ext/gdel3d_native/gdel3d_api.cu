
#include "gDel3D/GpuDelaunay.h"
#include <vector>

// Chay gDel3D (GPU split+flip, CPU star splaying) tren n diem float.
// Tra ve cac tet huu han (khong chua diem vo cuc), chi so theo thu tu dau vao.
void gdel3d_run(const float* xyz, int n, std::vector<int>& tets,
                double* total_ms, int* fail_verts)
{
    Point3HVec pts(n);
    for (int i = 0; i < n; ++i) {
        pts[i]._p[0] = (RealType) xyz[3 * i + 0];
        pts[i]._p[1] = (RealType) xyz[3 * i + 1];
        pts[i]._p[2] = (RealType) xyz[3 * i + 2];
    }

    GDelParams params;              // mac dinh: sorting + splaying bat
    GpuDel triangulator(params);
    GDelOutput out;
    triangulator.compute(pts, &out);

    const int inf = n;              // diem vo cuc nam sau diem cuoi cung
    tets.clear();
    tets.reserve(out.tetVec.size() * 4);
    for (size_t t = 0; t < out.tetVec.size(); ++t) {
        if (!isTetAlive(out.tetInfoVec[t])) continue;
        const Tet& tet = out.tetVec[t];
        bool finite = true;
        for (int k = 0; k < 4; ++k)
            if (tet._v[k] < 0 || tet._v[k] >= inf) finite = false;
        if (!finite) continue;
        for (int k = 0; k < 4; ++k) tets.push_back(tet._v[k]);
    }
    *total_ms   = out.stats.totalTime;
    *fail_verts = out.stats.failVertNum;
}
