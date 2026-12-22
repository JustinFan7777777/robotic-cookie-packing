/** Create an evidence slide only for a verified return and same-object retry. */
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const {createCanvas,loadImage} = require("@napi-rs/canvas");
const dir = process.argv[2];
const run = JSON.parse(fs.readFileSync(path.join(dir,"audit.json"),"utf8"));
const bad = run.attempts.find(a=>a.outcome==="detected" && a.retry?.same_column &&
  a.next_lift?.all_recovered && !a.retry.blocked && a.raised_ids.length>0);
assert(bad, "No immediate same-object regrasp to illustrate");
const good = run.attempts.find(a=>a.attempt===bad.next_lift.attempt);
const tilt=Boolean(run.tilt_pick);
if(tilt){
  assert(run.operator_label==="Skydive" && bad.visual_veto && bad.robust_tilt && good.robust_tilt);
  assert.deepEqual(bad.raised_ids,good.raised_ids);
  assert(good.executed_phase==="move_to_slot" && bad.return.max_tilt_deg<=25);
}
assert(good.outcome==="correct_carry" && good.planned===bad.planned);
assert(good.robust_ids && bad.robust_ids && run.success);
const events = fs.readFileSync(path.join(dir,"trace.jsonl"),"utf8").trim().split("\n").map(JSON.parse);
const retry = events.find(r=>r.kind==="accepted" && r.step===bad.retry.pick_step && r.choice===bad.column);
assert(retry);
const canvas=createCanvas(1920,1080), g=canvas.getContext("2d");
const mint="#82edc9", ink="#f4f9f9", dim="#b6cccc", amber="#ffcb88", bg="#0c171c", panel="#1b2d33";
function text(value,x,y,size,color=ink,weight=600,align="left",family="Arial",max=1800) {
  g.fillStyle=color; g.textAlign=align; g.font=weight+" "+size+"px "+family;
  assert(g.measureText(value).width<max, value);
  g.fillText(value,x,y);
}
function box(x,y,w,h,c,r=0) {
  g.fillStyle=c; g.beginPath(); g.roundRect(x,y,w,h,r); g.fill();
}
const mono=(s,x,y,c=dim,align="left")=>text(s,x,y,23,c,600,align,"Menlo");
const ids=a=>a.raised_ids.join(", ");
async function draw() {
  box(0,0,1920,1080,bg);
  mono("A3    /    MUJOCO    /    LIVE OPERATOR STUDY",64,72,mint);
  mono("SEED "+run.seed+"    /    TRIAL 0"+run.trial,1856,72,dim,"right");
  text(tilt?"Skydive vetoed a grasp that passed the contact check":
    "Skydive requested a retry after a partial grasp",64,166,tilt?63:70);
  text(tilt?"One cookie was tilted and shifted in simulation. V1 counted five and was ready to transfer the load.":
    "We narrowed one grasp in the simulator. The screen still showed a plan for "+bad.planned+" cookies.",66,227,34,dim,400);
  const loadNote=a=>a.raised_ids.length+" lifted   /   "+(tilt?a.max_tilt_deg.toFixed(2)+"° max tilt":a.planned+" planned");
  const columns=[
    [bad.ticket,"wrist",bad.step,"Return to source",loadNote(bad),amber],
    [retry.ticket,"front",retry.step,"Pick "+bad.column+" again","The arm returned the load.",ink],
    [good.ticket,"wrist",good.step,"Carry to target",loadNote(good),mint],
  ];
  for(const [i,[ticket,view,step,title,note,accent]] of columns.entries()){
    const x=64+i*604;
    box(x,272,583,581,panel,18);
    const jpg="decision-"+String(ticket).padStart(2,"0")+"-"+view+".jpg";
    const image=await loadImage(path.join(dir,jpg));
    mono("0"+(i+1)+"   /   "+(view==="wrist"?"WRIST":"FRONT"),x+27,320,accent);
    mono("STEP "+step,x+555,320,dim,"right");
    g.save();g.beginPath();g.roundRect(x+104,345,375,375,12);g.clip();
    const zoom=tilt && view==="wrist"?2:1;
    g.drawImage(image,x+104-187.5*(zoom-1),345-187.5*(zoom-1),375*zoom,375*zoom);g.restore();
    text(title,x+291,780,40,accent,700,"center","Arial",550);
    text(note,x+291,825,28,dim,400,"center","Arial",550);
  }
  text("Object IDs",66,924,30,dim);
  text("["+ids(bad)+"]     →     ["+ids(good)+"]",267,924,30,mint,600,"left","Menlo",970);
  text("Final score   "+run.score+" / "+run.goal+" cookies",1854,924,33,ink,700,"right");
  box(64,958,1792,2,"#354b50");
  text(tilt?"The same five cookies came back up. IDs and angles were measured offline. Skydive saw the camera views and plan.":
    "Object IDs and counts come from a post-run check. The tactile controller also flagged the incorrect load.",65,1020,tilt?28:30,dim,400);
  fs.writeFileSync(path.join(dir,tilt?"tilt.png":"recovery.png"),canvas.toBuffer("image/png"));
}
draw().catch(e=>{ console.error(e);process.exitCode=1 });
