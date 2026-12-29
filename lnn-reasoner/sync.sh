#!/bin/sh
# copy code, data and run outputs from the local work dir to the shared project folder
rsync -a --exclude '__pycache__' --exclude 'cands.pt' /home/user/lnnr/ /mnt/project-files/lnn-reasoner/ 2>/dev/null || cp -ru /home/user/lnnr/. /mnt/project-files/lnn-reasoner/
