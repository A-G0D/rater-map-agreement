import os,sys,subprocess,time,socket,json,pathlib,urllib.request
from playwright.sync_api import sync_playwright
base=pathlib.Path.cwd()
for n in ['rater-map']:
 os.chdir(pathlib.Path(__file__).resolve().parent)
 print(n,flush=True)
 out=subprocess.run([sys.executable,"-B","-m","unittest","-q"],capture_output=True,text=True,timeout=45)
 print(out.returncode,out.stdout[-320:],out.stderr[-450:],flush=True)
 assert out.returncode == 0
 with socket.socket() as sock:
  sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
 url="http://127.0.0.1:"+str(port)
 proc=subprocess.Popen([sys.executable,"-B","app.py",str(port)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 try:
  for i in range(30):
   try:urllib.request.urlopen(url,timeout=1).close();break
   except:time.sleep(.1)
  with sync_playwright() as p:
   b=p.chromium.launch(headless=True,args=["--disable-gpu","--disable-background-networking"])
   page=b.new_page(viewport={"width":1200,"height":850})
   page.set_default_timeout(6000);errors=[];requests=[]
   page.on("pageerror",lambda e:errors.append(str(e)))
   page.on("response",lambda r:requests.append((r.url.replace(url,"")[:40],r.status)))
   page.route("**/*",lambda route:route.continue_() if route.request.url.startswith(url+"/") else route.abort())
   page.goto(url,wait_until="networkidle")
   val=page.locator("#resultSummary");old=val.inner_text()
   t=time.monotonic();page.locator("#demoRun").click();page.wait_for_load_state("networkidle")
   page.wait_for_timeout(150)
   print("demo ms incl wait",round((time.monotonic()-t)*1000),"before",old[:145],"after",val.inner_text()[:210],requests[-5:],errors[:3],flush=True)
   for w in [1200,390]:
    page.set_viewport_size({"width":w,"height":855})
    print(w,page.evaluate("document.documentElement.scrollWidth"),flush=True)
   if n=="rater-map":
    csv=page.input_value("#csv")
    with page.expect_response("**/api/analyze") as res:page.set_input_files("#file",{"name":"demo.csv","mimeType":"text/csv","buffer":csv.encode()})
    assert res.value.ok
    with page.expect_response("**/api/analyze") as res:page.locator("#disp button").first.click()
    assert res.value.ok
    assert "1 adjudicated" in val.inner_text()
    page.fill("#csv","unsubmitted edit")
    with page.expect_download() as saved:page.click("#saveSession")
    content=saved.value.path().read_bytes()
    data=json.loads(content)
    assert data["csv"]==csv and len(data["decisions"])==1
    page.reload(wait_until="networkidle")
    assert "0 adjudicated" in val.inner_text()
    def restore(payload):
     page.set_input_files("#restoreSession",{"name":"work.json","mimeType":"application/json","buffer":payload})
    with page.expect_response("**/api/analyze") as valid:restore(content)
    assert valid.value.ok
    page.get_by_text("Restored work.json").wait_for()
    assert "1 adjudicated" in val.inner_text()
    data["decisions"]={"unknown_item":"a"}
    with page.expect_response("**/api/analyze") as bad:restore(json.dumps(data).encode())
    assert bad.value.status==400
    page.get_by_text("Error: Unknown item").wait_for()
    assert page.input_value("#csv")==csv
    restore(b"{")
    page.get_by_text("Error: Session file is not valid JSON").wait_for()
    with page.expect_download() as retry:page.click("#saveSession")
    assert retry.value.path().read_bytes()==content
    assert 'last valid review. 1 adjudicated' in val.inner_text()
    exp="#exp"
   else:
    with page.expect_download() as blob:page.click("#exj")
    with page.expect_response("**/api/evaluate") as res:page.set_input_files("#imp",str(blob.value.path()))
    assert res.value.ok
    with page.expect_response("**/api/evaluate") as res:page.locator("#thr").press("ArrowRight")
    assert res.value.ok
    print(page.locator(".cards").inner_text()[:128])
    exp="#exc"
   with page.expect_download() as dl:page.click(exp)
   print("export",dl.value.suggested_filename,dl.value.path().stat().st_size,val.inner_text()[:78])
   assert not errors and dl.value.path().stat().st_size>20
   b.close()
 except Exception:raise
 finally:proc.terminate();proc.wait(timeout=4)