"""SaltSGD: HybridSGD's feature x sample process grid, carried over to wide MLPs.

Modules (read in this order):
    cli        command line, grid shape per mode
    grid       R x C grid, row_comm (feature team) and col_comm (sample team)
    data       load this rank's rows x feature block; make batches
    model      feature-split first layer + replicated upper MLP
    comm       every MPI message, timed and byte-counted; the row Allreduce autograd function
    flat       one flat buffer for all params (one MPI call averages the model)
    schedules  when to average: fixed, adacomm, postlocal, drift (ours)
    averaging  column averaging, row Bcast, drift measure, averaged copy for evaluation
    evaluate   accuracy / loss over a split
    trainer    the training loop for every mode
    summary    result numbers and test dumps
    results    JSON, environment info, targets
    torchddp   process-group setup for the PyTorch DDP baseline
"""
