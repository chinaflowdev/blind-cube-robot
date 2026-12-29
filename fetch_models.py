# Download Panda + Shadow Hand models from MuJoCo Menagerie (Apache-2.0)
import os,urllib.request,json
BASE='https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/main'
def get(url,path):
    os.makedirs(os.path.dirname(path),exist_ok=True)
    if os.path.exists(path):return
    urllib.request.urlretrieve(url,path);print(path)
def assets(repo_dir,local):
    req=urllib.request.Request(f'https://api.github.com/repos/google-deepmind/mujoco_menagerie/contents/{repo_dir}/assets',
        headers={'User-Agent':'blind-cube-robot'})
    for f in json.load(urllib.request.urlopen(req)):
        get(f'{BASE}/{repo_dir}/assets/{f["name"]}',f'{local}/assets/{f["name"]}')
get(f'{BASE}/franka_emika_panda/panda_nohand.xml','panda/panda_nohand.xml')
assets('franka_emika_panda','panda')
get(f'{BASE}/shadow_hand/right_hand.xml','shadow_hand/right_hand.xml')
assets('shadow_hand','shadow_hand')
print('done')
