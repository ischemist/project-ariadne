for dir in */; do
    # 1. Arrange: clean up name and skip irrelevant/existing dirs
    original_dir=${dir%/} # remove trailing slash from glob match
    if [[ "$original_dir" == r2-ft* || "$original_dir" == g1-runs ]]; then
        continue
    fi

    # 2. Act: generate the new target directory name with chained substitutions
    #    - ${var/pattern/replacement} is bash parameter expansion
    target_dir="r2-ft-${original_dir}"
    target_dir=${target_dir/TLSe/T-TL-TLSe-TSe} # replace model type
    target_dir=${target_dir/lr=*/lr=1e-4}      # replace learning rate

    # 3. Assert & Execute: check if target exists, then create and copy
    if [ -d "$target_dir" ]; then
        echo "  (info) skipping ${original_dir}, target exists: ${target_dir}"
    elif [ ! -f "${original_dir}/config.yaml" ]; then
        echo "  (warn) skipping ${original_dir}, no config.yaml found"
    else
        echo "creating ${target_dir}"
        mkdir -p "$target_dir"
        cp "${original_dir}/config.yaml" "${target_dir}/config.yaml"
    fi
done

echo "done."
