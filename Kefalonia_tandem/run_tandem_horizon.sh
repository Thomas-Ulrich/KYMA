#!/bin/bash
#SBATCH -J tandem
#SBATCH -o logs/%j.out
#SBATCH -A EAR24034
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH -t 00:10:00


module load gcc/15.3.0 cuda/13.3 ucx/1.22.0 ucc/1.9.0 openmpi/5.0.11
module use /home1/09160/ulrich/spack-modules/linux-rocky10-neoverse_v2
module load tandem

export TANDEM_BIN=tandem

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
ulimit -Ss 2097152

ibrun bash -c '
    lr=${OMPI_COMM_WORLD_LOCAL_RANK:?local rank not set}
    export CUDA_VISIBLE_DEVICES=$lr
    socket=$((lr / 2))   # GPUs 0,1 on CPU 0; GPUs 2,3 on CPU 1
    echo "$(hostname) rank=$lr gpu=$CUDA_VISIBLE_DEVICES socket=$socket"
    exec numactl --cpunodebind=$socket --membind=$socket "$TANDEM_BIN" "$@"
' _ Kefalonia_duplex_5km.toml --mg_coarse_level 1 \
    --petsc -options_file solver.cfg
