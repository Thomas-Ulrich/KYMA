#!/bin/bash
#SBATCH --chdir=./
#SBATCH -o logs/%j.%x.out
#SBATCH -e logs/%j.%x.out

#SBATCH --job-name=tandem
#SBATCH --ntasks-per-node=32
#SBATCH --nodes=6
#SBATCH --mail-type=all
#SBATCH --time=24:00:00
#SBATCH --mem=0

#2 km mesh, best config, 2 GF per nodes, each 32 tasks

echo "Allocated nodes: ${SLURM_JOB_NUM_NODES:-1}"
echo "Tasks per node: ${SLURM_TASKS_PER_NODE}"
#echo "Allocated GPUs in node: $SLURM_JOB_GPUS"
CPU_BIND="core"
ulimit -Ss 2097152
tandem_exe=tandem
mpirun --cpu-bind=$CPU_BIND $tandem_exe Kefalonia_duplex_2km.toml --mg_coarse_level 1 --petsc -options_file options_thethys.cfg -log_view
