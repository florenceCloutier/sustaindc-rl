"""Diffusion-based stage-1 router for GeoJobsDC site_queue (Fast T2T model + CADO fine-tuning). Opt-in: nothing here
changes an existing method. See docs/diffusion_router.md.

    graph.py      problem instance at a decision epoch: job-site bipartite graph + the state needed to decode and
                  evaluate a routing offline
    decode.py     heatmap / scores -> routing, with the forecast-only planners' admission test (deterministic)
    evaluator.py  fast CO2 (+ lateness) of a routing over the lookahead window, stage 2 approximated
    labels.py     label generation with B1 forecast-only per-job (mpc_fc_step_med_nobundle) on training days
"""
