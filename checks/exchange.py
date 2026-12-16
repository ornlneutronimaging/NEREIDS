from pathlib import Path
import json,sys,os,subprocess,shutil,tempfile,h5py
kit=Path(__file__).resolve().parent
h=sys.argv[1]
sha=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
print(h,sha,flush=True)
work=Path(tempfile.mkdtemp(dir=os.environ['L']))
source=kit/'fixtures'
linked=work/'linked'
shutil.copytree(kit/'linked',linked)
for p in linked.glob('*.nrd.h5'):
 with h5py.File(p,'r+') as f:
  a=f['data/links'].attrs
  for key in list(a):a.modify(key,str(linked/a[key]))
os.environ['LINKED_FIXTURES']=str(linked)
src,out=work/'input',work/'saved'
src.mkdir()
out.mkdir()
for p in source.glob('[a-z]*'):
 if p.is_file(): shutil.copyfile(p,src/p.name)
print(work,flush=True)
for p in src.glob('*.fit.ron'):
 with h5py.File(src/(p.name[:-8]+'.text.nrd.h5'),'r') as f:
  assert p.read_bytes()==f['results/fit_report'][()].tobytes()
parents={}
base=(kit/'exchange.rs').read_text()
extra=''
p=Path('apps/gui/src/startup.rs')
original=p.read_text()
assert not subprocess.check_output(['git','status','--porcelain'])
tests=['startup::review_open_fixtures','startup::review_derived_v1','startup::fits_embedded_project_in_both_panels']
if h!='1015':
 tests+=['startup::review_session_reference_flow','guided::load::tests::open_beam_grid_in_either_load_order','guided::analyze::fit_input_tests::saved_input_choice_selects_pair_or_normalized_data']
tests+=['startup::linked_exchange']
try:
 p.write_text(original+'\n'+base+'\n'+extra)
 subprocess.run('cargo test --offline -j 1 -p nereids-gui --bin nereids-gui -- --exact --test-threads=1'.split()+tests,env={**os.environ,'REVIEW_IN':str(src),'REVIEW_OUT':str(out)},check=True)
finally:
 assert p.read_text()==original+'\n'+base+'\n'+extra
 p.write_text(original)
def read(name):return json.loads((out/name).read_text())
if h!='1015':
 flow=read("session_reference_flow.json")
 assert flow['stored_text_has_reference'] and flow['matches_groups_after_resume'],flow
 assert flow['after_resume']==flow['after_load_attempt'] and flow['after_resume']['reference']=={'temperature_k':293.6,'densities':[.001],'sensitivities':False},flow
 print('PASS resumed reference values after failed open')
def check(old,new,key):
 if isinstance(old,dict):
  assert isinstance(new,dict),(key,type(new))
  for k,v in old.items():
   assert k in new,(key,k)
   check(v,new[k],key+'/'+k)
 elif isinstance(old,list):
  assert isinstance(new,list) and len(old)==len(new),key
  for i,(x,y) in enumerate(zip(old,new)):check(x,y,key+'/'+str(i))
 else:assert old==new,(key,old,new)
for f in sorted(src.glob("*.nrd.h5")):
 name=f.name[:-7]
 ref=json.loads((src/(name.split('.')[0]+'.next.json')).read_text())
 for suffix in ['','.resaved','.entered']:
  r=read(name+suffix+'.lib.json')
  g=read(name+suffix+'.gui.json')
  assert 'temperature_k' in r,(name,suffix,r)
  for k in ['fit','map','calibration']:
   check(ref[k],r[k],name+suffix+'/'+k)
  temp=ref["temperature_k"]
  if suffix=='.entered': expected=293.6
  elif temp in [293.6,296.]:expected=None
  else:expected=temp
  if h in ('combo4','combo5'):
   assert g['fit_input']=='RawCounts' and r['fit_input']==('raw_counts' if suffix else ref['fit_input'])
   arm=ref['counts']['spectrum']['temperature']
   t=arm.get('Fixed',arm.get('Free',{}).get('start'))
   current=293.6 if suffix=='.entered' else None if t in (293.6,296.) else t
   assert g['temperature_k']==current,(name,suffix,current,g['temperature_k'])
   assert r['temperature_k']==(current if suffix else expected),(name,suffix,r['temperature_k'])
  else:assert r["temperature_k"]==g["temperature_k"]==expected,(name,suffix,expected,r["temperature_k"],g["temperature_k"])
  assert r["fit_temperature"]==g["fit_temperature"]==ref["fit_temperature"],(name,suffix,ref['fit_temperature'],g)
  for panel in ('counts','transmission'):
   before=ref[panel]['spectrum']['temperature']
   if suffix=='.entered' and panel==('counts' if h in ('combo4','combo5') or ref['fit_input']=='raw_counts' else 'transmission'):
    if 'Free' in before:before['Free']['start']=293.6
    else:before['Fixed']=293.6
   elif before.get('Fixed',before.get('Free',{}).get('start')) in (293.6,296.):
    before=None
    if not suffix or h in ('held','pred','source','session') and suffix=='.resaved':assert panel.capitalize() in g['notice_detail'] and '293.6 K' in g['notice_detail'],(name,g)
   if h!='combo1' and before and 'Free' in before:before['Free']['bound_source']='Unknown'
   assert r[panel]['spectrum']['temperature']==before,(name,suffix,panel,before)
  if h!='1015' and suffix=='.entered':
   assert g['extra']['reference']['sensitivities'] is False,(name,g)
   assert g['extra']['reference']['temperature_k']==293.6 and g['extra']['reference']['densities']==[.001],(name,g)
 print('project ok',name)
for f in sorted(src.glob('session*.ron')):
 r=read(f.stem+'.json')
 expected=r['decoded']['temperature_k']
 if expected==293.6:expected=None
 assert r['temperature_k']==r['resaved_temperature_k']==expected,(f,r)
 if h in ('held','pred','source','session'):
  for phrase in ['293.6 K','1 and 1','No separate reference values']:
   assert (phrase in r['notice_detail'])==(phrase in r['resaved_notice_detail']),(f,phrase,r['notice_detail'],r['resaved_notice_detail'])
 print('session ok',f.stem)
for row in read('derived.json'):
 if row['case']=='v1_321_asis':assert row['temperature_k']==321
 else:
  assert row['temperature_k'] is None,row
  assert ('296 K' if '296' in row['case'] else '293.6 K') in row.get('notice_detail',row.get('load_notice','')),row
  if row['case'].endswith('_free'):assert row['fit_temperature'],row
assert len(list(src.glob('*.nrd.h5')))==20+len(parents) and len(list(src.glob('session*.ron')))==9+len(parents)//2
print("PASS 13 projects, 7 text copies, 9 sessions, 5 schema-1 checks, 2 session presets")
