# . ./env.sh      (from this folder, before build.py)
# This engine can stand in any folder. Nothing here is secret; there are no keys.
export ENGINE_ROOT="$(pwd -P)"
export PYTHONPATH="$ENGINE_ROOT/src:$ENGINE_ROOT/tools" PYTHONSAFEPATH=1
export PY="${PY:-python3}" BPY="${BPY:-python3}"          # BPY: a Python that has Blender's bpy module, only for pictures
export NUMBA_NUM_THREADS="${ENGINE_THREADS:-4}" THREADS="${ENGINE_THREADS:-4}"
mkdir -p run out/_cache checks versions
