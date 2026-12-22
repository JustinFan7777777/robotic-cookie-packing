/** Build a two-instruction comparison from verified, same-frame decisions. */
const fs = require("node:fs");
const {join} = require("node:path");
const assert = require("node:assert/strict");
const {createCanvas,loadImage} = require("@napi-rs/canvas");
const dir=process.argv[2];
const t=JSON.parse(fs.readFileSync(join(dir,"tolerance.json")));
const offsets=JSON.parse(fs.readFileSync(join(dir,"wrist-offsets.json")));
const history=t.matched_decisions_through_first_difference;
const [bad,good]=[history[3],history[5]];
assert(t.last_gate_all_files_equal && t.all_displayed_main_views_equal);
assert(bad.original==="return" && bad.followup==="return" && bad.max_tilt_deg>25);
assert(good.original==="return" && good.followup==="carry" && good.max_tilt_deg<1);
assert.deepEqual(bad.raised_ids,good.raised_ids);
assert(t.exploratory_run.attempts[1].corrected);
const W=1920,H=1080,canvas=createCanvas(W,H),g=canvas.getContext("2d");
const mint="#82edc9",white="#f4f9f9",dim="#b6cccc",amber="#ffcb88",bg="#0c171c",panel="#1b2d33";
function text(msg,x,y,size,color=white,weight=600,align="left",font="Arial",width=1792){
  g.fillStyle=color;g.textAlign=align;g.font=weight+" "+size+"px "+font;
  assert(g.measureText(msg).width<width,msg);g.fillText(msg,x,y);
}
function box(x,y,w,h,c,r=0){g.fillStyle=c;g.beginPath();g.roundRect(x,y,w,h,r);g.fill()}
const mono=(s,x,y,c=dim,align="left")=>text(s,x,y,23,c,600,align,"Menlo");
async function draw(){
  box(0,0,W,H,bg);
  mono("A3    /    SKYDIVE    /    EXPLORATORY FOLLOW-UP",64,74,mint);
  mono("COLUMN C    /    SEED 20000",1856,74,dim,"right");
  text("How much misalignment should trigger a retry?",64,167,70);
  text("Both runs rejected the tilted load. At the next lift, the three camera images matched byte for byte.",65,232,34,dim,400);
  for(const [i,a] of [bad,good].entries()){
    const x=64+i*483;
    const jpg="decision-"+String(a.ticket).padStart(2,"0")+"-wrist.jpg";
    const im=await loadImage(join(dir,"..",t.original,jpg));
    const offset=offsets.find(r=>r.run===t.original&&r.step===a.step).edges_by_contrast["70"].center_minus_neighbors_px;
    box(x,290,462,576,panel,17);
    mono("STEP "+a.step,x+26,341,i?mint:amber);
    mono("WRIST  2×",x+436,341,dim,"right");
    g.save();g.beginPath();g.roundRect(x+38,368,386,386,12);g.clip();
    g.drawImage(im,64,64,128,128,x+38,368,386,386);g.restore();
    text(a.max_tilt_deg.toFixed(2)+"° tilt",x+231,802,34,i?mint:amber,700,"center");
    text("Center edge "+Math.abs(offset)+" px "+(offset>0?"lower":"higher"),x+231,841,27,dim,400,"center");
  }
  const x=1074;
  mono("DECISION AT STEP "+good.step,x,340,mint);
  for(const [i,label,button,score,note] of [
    [0,"Original instruction","Return again",t.original_score,"Three returns exhausted the retry budget."],
    [1,"With a stated tolerance","Carry",t.exploratory_run.score,"Allow small offsets in a parallel group."],
  ]){
    const y=412+236*i,accent=i?mint:amber;
    text(label,x,y,35,white);text(button,x,y+72,51,accent,700);
    text(score+" / 10",1856,y+72,48,accent,700,"right");
    text(note,x,y+130,30,dim,400);
    if(!i)box(x,y+172,782,2,"#385055");
  }
  box(64,918,1792,2,"#385055");
  text("We added a tolerance of about one fifth of the visible cookie length after observing the failure.",65,976,30,white,500);
  text("One repeat on the same seed. Pixel offsets and angles were measured after the run. Generalization remains untested.",65,1024,28,dim,400);
  fs.writeFileSync(join(dir,"tolerance.png"),canvas.toBuffer("image/png"));
}
draw().catch(err=>{console.error(err);process.exitCode=1});
