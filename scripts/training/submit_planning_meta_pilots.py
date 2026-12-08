"""Submit held, typed-GPU candidates; release only after recording all IDs.

Run on the Slurm head node. The worker atomically claims one run before any
GPU work, then cancels only siblings listed in that run's candidate_ids.txt.
"""
import argparse
import json
from pathlib import Path
import subprocess


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('campaign',type=Path)
    a=p.parse_args()
    campaign=a.campaign.resolve()
    m=json.loads((campaign/'manifest.json').read_text())
    ledger=campaign/'submissions.json'
    partial=campaign/'submissions.partial.json'
    assert not ledger.exists() and not partial.exists(), 'Existing submissions; inspect before retrying'
    subprocess.run(['sha256sum','--quiet','-c','INPUTS.sha256'],cwd=campaign,check=True)
    subprocess.run(['sha256sum','--quiet','-c','SOURCE.sha256'],cwd=m['source'],check=True)
    for r in m['runs']:
        assert json.loads((Path(r['directory'])/'preflight_cpu.json').read_text())['status']=='PASS'
    records=[]
    try:
        for r in m['runs']:
            assert not (Path(r['directory'])/'selected').exists()
            ids=[]
            for partition in r['gpu_candidates']:
                command=['sbatch','--parsable','--hold','--no-requeue','--nodes=1','--ntasks=1',
                         '--cpus-per-task=12','--mem=62000M','--time=7-00:00:00',
                         '--partition='+partition,'--gres=gpu:'+partition+':2',
                         '--job-name=meta-bl'+str(m['batch_length'])+'-'+r['game']+'-s001-'+partition,
                         '--chdir='+str(campaign),'--output='+str(campaign/'slurm/%x-%j.out'),
                         '--error='+str(campaign/'slurm/%x-%j.err'),
                         str(campaign/'launch.slurm'),str(campaign),r['game']]
                job=subprocess.check_output(command,text=True).strip().split(';')[0]
                assert job.isdigit(),job
                ids.append(job)
                records.append(dict(game=r['game'],partition=partition,job_id=job,command=command))
                partial.write_text(json.dumps(records,indent=2)+'\n')
            (Path(r['directory'])/'candidate_ids.txt').write_text('\n'.join(ids)+'\n')
        ledger.write_text(json.dumps(records,indent=2)+'\n')
    except BaseException:
        for record in records:
            subprocess.run(['scancel',record['job_id']],check=False)
        raise
    for record in records:
        subprocess.run(['scontrol','release',record['job_id']],check=True)
    (campaign/'released.json').write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps(records,indent=2))

if __name__=='__main__': main()
