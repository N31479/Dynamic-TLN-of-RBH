from realaxis import *
rows=[]
for p,u,w in [('polar',.97,.7875),('axial',.9,.8325),('axial',.97,.87375),('axial',.97,.55)]:
    model=background('fan_wang',u)
    c=master.SolverControls(horizon_offset=2e-5,match_radius=18.,asymptotic_cycles=35.,minimum_outer_radius=300.,rtol=1e-9,atol=1e-11,max_step_phase=.25,max_step_radius=5.)
    v=master.response_matrix(model,p,w,c)[0,0]
    a,b=[response('fan_wang',p,u,[w],step=t)[0] for t in [.035,.014]]
    rows.append(dict(parity=p,u=u,w=w,original_abs=abs(v),direct_abs=abs(a),relative=abs(a/v-1),finer_relative=abs(b/v-1)))
    print(rows[-1],flush=True)
write('solver_comparison',rows)
