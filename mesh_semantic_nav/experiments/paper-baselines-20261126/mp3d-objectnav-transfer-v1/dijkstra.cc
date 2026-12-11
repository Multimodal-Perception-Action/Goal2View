// Port of dual_map/upstream/planning.multi_source_goals, including (cost,row,col) heap ties.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <utility>
#include <vector>
extern "C" int solve(int h,int w,const uint8_t* free,const uint8_t* goals,int start,double* dist,int* parent) {
    using Node=std::pair<double,int>;
    std::priority_queue<Node,std::vector<Node>,std::greater<Node>> queue;
    std::fill(dist,dist+h*w,std::numeric_limits<double>::infinity());
    std::fill(parent,parent+h*w,-1);
    for(int i=0;i<h*w;++i) if(free[i]&&goals[i]) {dist[i]=0;queue.push({0,i});}
    const int dr[]={-1,1,0,0,-1,-1,1,1},dc[]={0,0,-1,1,-1,1,-1,1};
    while(!queue.empty()){
        const auto item=queue.top();queue.pop();
        int u=item.second, r=u/w,c=u%w;
        if(item.first!=dist[u]) continue;
        if(u==start) return 1;
        for(int k=0;k<8;++k){
            int y=r+dr[k],x=c+dc[k];
            if(x<0||y<0||x>=w||y>=h) continue;
            int v=y*w+x;
            if(!free[v] || (k>=4&&(!free[y*w+c]||!free[r*w+x]))) continue;
            double cost=item.first+(k<4?1.:std::sqrt(2.));
            if(cost<dist[v]){dist[v]=cost;parent[v]=u;queue.push({cost,v});}
        }
    }
    return 0;
}

