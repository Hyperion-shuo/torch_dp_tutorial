import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

def run(rank_id, size):
    # Each rank has a tensor of size (size * 2), which will be reduced and then scattered
    tensor = torch.arange(2 * size, dtype=torch.int64) + 1 + 2 * rank_id
    print('before reduce_scatter', ' Rank ', rank_id, ' has data ', tensor)

    # Output tensor receives one chunk (of size 2) after reduce + scatter
    output = torch.zeros(2, dtype=torch.int64)

    # Use reduce_scatter_tensor: input is a single contiguous tensor (not a list)
    # Gloo backend supports reduce_scatter_tensor but NOT reduce_scatter
    dist.reduce_scatter_tensor(output, tensor, op=dist.ReduceOp.SUM)
    print('after reduce_scatter', ' Rank ', rank_id, ' has data ', output)


def init_process(rank_id, size, fn, backend='gloo'):
    """ Initialize the distributed environment. """
    os.environ['MASTER_ADDR'] = '127.0.0.1'
    os.environ['MASTER_PORT'] = '29500'
    dist.init_process_group(backend, rank=rank_id, world_size=size)
    fn(rank_id, size)


if __name__ == "__main__":
    size = 4
    processes = []
    mp.set_start_method("spawn")
    for rank in range(size):
        p = mp.Process(target=init_process, args=(rank, size, run))
        p.start()
        processes.append(p)

    for p in processes:
        p.join()
