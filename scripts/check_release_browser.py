"""Exercise the offline demo in real Firefox through local WebDriver HTTP."""
import argparse
import base64
import json
import os
from pathlib import Path
import socket
import shutil
import subprocess
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);parser.add_argument('--headless',action='store_true');args=parser.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    profile=ROOT/'results/release_browser_20261206/profiles';profile.mkdir(parents=True,exist_ok=True)
    sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1];sock.close()
    driver=shutil.which('geckodriver')
    if not driver:raise RuntimeError('Install Firefox/geckodriver separately to run the optional browser check')
    log=(out/'geckodriver.log').open('w');proc=subprocess.Popen([driver,'--port',str(port),'--profile-root',str(profile)],stdout=log,stderr=subprocess.STDOUT)
    url=f'http://127.0.0.1:{port}';session=None
    def call(method,path,body=None):
        request=urllib.request.Request(url+path,data=None if body is None else json.dumps(body).encode(),method=method,headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=60) as response:result=json.load(response)
        if isinstance(result.get('value'),dict) and result['value'].get('error'):raise RuntimeError(result)
        return result.get('value')
    try:
        for _ in range(60):
            try:call('GET','/status');break
            except Exception:time.sleep(.2)
        # Use a visible real Firefox on the existing desktop. No personal profile.
        new=call('POST','/session',{'capabilities':{'alwaysMatch':{'browserName':'firefox','moz:firefoxOptions':{'args':['-headless'] if args.headless else []}}}});session=new['sessionId'];prefix='/session/'+session
        def execute(script):return call('POST',prefix+'/execute/sync',{'script':script,'args':[]})
        def click(selector):
            e=call('POST',prefix+'/element',{'using':'css selector','value':selector});identity=e['element-6066-11e4-a52e-4f735466cecf'];call('POST',prefix+'/element/'+identity+'/click',{})
        call('POST',prefix+'/window/rect',{'width':1440,'height':1000})
        call('POST',prefix+'/url',{'url':(ROOT/'docs/current/demo/index.html').as_uri()})
        assert execute('return document.title')=='Task Placement Policies: Heuristics versus Deep Reinforcement Learning'
        assert execute('return document.querySelector("#extensions").textContent.includes("Nairobi")')
        counts=[]
        for case in range(3):
            execute(f'document.querySelector("#case").selectedIndex={case}; document.querySelector("#case").dispatchEvent(new Event("change"));')
            count=execute('return document.querySelector("#policy").options.length');counts.append(count)
            for policy in range(count):
                execute(f'document.querySelector("#policy").selectedIndex={policy}; document.querySelector("#policy").dispatchEvent(new Event("change"));')
                assert execute('return Number(document.querySelector("#step").value)')==0
                click('#next');assert execute('return Number(document.querySelector("#step").value)')==1
                click('#prev');assert execute('return Number(document.querySelector("#step").value)')==0
                execute('const s=document.querySelector("#step");s.value=s.max;s.dispatchEvent(new Event("input"));')
                assert execute('return document.querySelector("#next").disabled')
            click('#play');time.sleep(.8);assert execute('return Number(document.querySelector("#step").value)')>0
            click('#play');value=execute('return Number(document.querySelector("#step").value)');time.sleep(.5);assert execute('return Number(document.querySelector("#step").value)')==value
        execute('window.scrollTo(0,0)');(out/'demo_top.png').write_bytes(base64.b64decode(call('GET',prefix+'/screenshot')))
        execute('document.querySelector("#extensions").scrollIntoView()');(out/'demo_extensions.png').write_bytes(base64.b64decode(call('GET',prefix+'/screenshot')))
        execute('document.querySelector("#extensions h3:last-of-type").scrollIntoView()');(out/'demo_aer.png').write_bytes(base64.b64decode(call('GET',prefix+'/screenshot')))
        result={'passed':True,'browser':'Firefox','headless':args.headless,'profile':'isolated campaign profile, not user profile','source':'file:// offline HTML','cases':3,'traces':sum(counts),'case_and_policy_switch':True,'play_pause':True,'prev_next':True,'range_input_dispatch':True,'extension_and_aer_tables':True,'screenshots':['demo_top.png','demo_extensions.png','demo_aer.png'],'scope':'Real browser functional automation and captured screenshots; no science inference or visual PDF review'}
        (out/'BROWSER_CHECK.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    finally:
        if session:
            try:call('DELETE','/session/'+session)
            except Exception:pass
        proc.terminate()
        try:proc.wait(timeout=10)
        except subprocess.TimeoutExpired:proc.kill()
        log.close()

if __name__=='__main__':main()
