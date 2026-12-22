/** Produce 16:9 figures from the independently recorded A3 trials. */
const assert=require("node:assert/strict"),fs=require("node:fs"),{join,dirname}=require("node:path");
const {createCanvas,loadImage}=require("@napi-rs/canvas");
const out=process.argv[2],preview=process.argv.includes("--preview");
const dst=preview?join(out,"progress"):out;
const data=JSON.parse(fs.readFileSync(join(dst,preview?"comparison.json":"analysis/comparison.json")));
const focus=preview?20201:JSON.parse(fs.readFileSync(join(out,"focus.json"))).seed;
const canvas=createCanvas(1920,1080),g=canvas.getContext('2d');
const green="#75e5c1",white="#eff7fa",grey="#bad0dc",gold="#ffd08a",blue="#99c3fc";
const bg="#0a151f",panel="#152836";
const names={always:"Fixed retries",once:"One look",foreground:"Foreground RGB",skydive:"Skydive"};
const methods=Object.keys(names);
function rect(x,y,w,h,c,r=0){
 g.fillStyle=c;g.beginPath();g.roundRect(x,y,w,h,r);g.fill();
}
function text(s,x,y,size,c=white,weight=600,max=1772,align="left",font="Arial"){
 g.font=weight+" "+size+"px "+font;g.fillStyle=c;g.textAlign=align;
 assert(g.measureText(s).width<=max,s+"  "+g.measureText(s).width);g.fillText(s,x,y);
}
function tag(s,x,y,c=grey,align="left",limit=1772){text(s,x,y,23,c,600,limit,align,"Menlo");}
function start(label,title,sub){
 rect(0,0,1920,1080,bg);
 tag("A3    /    VISUAL GRASP RECOVERY",72,68,green);
 tag(label,1848,68,grey,"right");
 text(title,72,158,63,white,700);
 text(sub,72,222,33,grey,500);
}
function end(s,t,file){
 rect(72,881,1776,2,"#375363");
 text(s,72,948,34,white,600);
 text(t,72,1013,28,grey,500);
 fs.writeFileSync(join(dst,file+".png"),canvas.toBuffer("image/png"));
}
function rates(){
 const get=(m,c)=>data.rates.find(r=>r.method===m&&r.condition===c);
 const solo=data.cases.filter(x=>x.verified_unique).length;
 const matched=data.cases.filter(x=>x.exposed_match).length;
 start("CONTROLLED STUDY   /   48 EPISODES","What happens when the next grasp is faulty?",
  "Six layouts per method. The control has one initial tilt. The challenge adds a second fault after two returns and a switch.");
 tag("CONTROL",598,313,blue,"center");
 tag("SECOND FAULT SCHEDULED",1285,313,gold,"center");
 rect(757,278,2,495,"#345061");
 const cols=[["Method",94],["Success",598],["Success",883],["Contained",1135],["Exposed",1378],["Return",1565],["Steps",1754]];
 for(const [i,[s,x]] of cols.entries())text(s,x,380,30,grey,600,230,i?"center":"left");
 for(const [i,m] of methods.entries()){
   const a=get(m,"single"),b=get(m,"double"),y=409+93*i;
   assert.equal(a.n,6);assert.equal(b.n,6);
   rect(72,y,1776,83,m==="skydive"?"#153c3d":panel,11);
   text(names[m],94,y+54,35,m==="skydive"?green:white,700,394);
   const nums=[a.success,b.success,b.contained,b.exposed,b.third_returns,Math.round(b.mean_steps)];
   nums.forEach((v,j)=>text(String(v)+(j===5?"":" / 6"),cols[j+1][1],y+54,34,m==="skydive"?green:white,600,178,"center","Menlo"));
 }
 text("Exposed counts actual injections on lift 3. Return counts requests on lift 3. Steps are episode averages.",72,831,28,grey,500);
 end(matched+" of 6 challenge cases reached matched second faults. Skydive alone recovered "+solo+" of those cases.",
 "Contained means full task credit, the expected source count and no spills. All assigned trials remain in the success rates.","results");
}
async function diagnosis(){
 const c=data.cases.find(x=>x.seed===focus&&x.condition==="double");
 const group=methods.map(m=>data.trials.find(r=>r.method===m&&r.seed===focus&&r.condition==="double"));
 const live=group[3],fg=group[2],third=live.attempts.find(a=>a.attempt===3);
 assert(group.every(Boolean));assert(c.exposed_match&&live.override&&third);
 assert(group.every(r=>r.third_state===live.third_state));
 const again=live.attempts.find(a=>a.attempt===4);
 assert(again&&again.column===third.column);
 const sameIds=JSON.stringify([...third.raised_ids].sort())===JSON.stringify([...again.raised_ids].sort());
 const edges=fg.third_rows,median=[...edges].sort((a,b)=>a-b)[2];
 const gap=Math.max(...edges.map(n=>Math.abs(n-median)));
 const raw=async (r,a)=>loadImage(join(dirname(out),r.run,"decision-"+String(a.ticket).padStart(2,"0")+"-wrist.jpg"));
 const clean=data.trials.find(r=>r.method==="skydive"&&r.condition==="single"&&r.seed===focus);
 const ok=clean.attempts.find(x=>x.attempt===3);
 assert(c.verified_unique&&c.unique_contained&&c.seed===20201);
 assert(sameIds&&gap===14&&again.choice==="return"&&ok.choice==="carry");
 assert.deepEqual(ok.edge_rows,edges);
 assert.deepEqual(third.edge_rows,edges);
 assert.equal(third.wrist,fg.attempts[2].wrist);
 assert(group.slice(0,3).every(r=>r.outside_ids.includes(41)));
 assert.deepEqual(live.actions.slice(-4),["A","carry","A","carry"]);
 start("SEED "+focus+"   /   SKYDIVE WRIST VIEWS","The same five edge readings hide two different grasps",
    "The RGB rule reads ["+edges.join(", ")+"] in both the control and the second fault. It carries both loads.");
 const panels=[[clean,ok,"Control",blue],[live,third,"Second fault",gold],[live,again,"Recheck",green]];
 for(const [i,[r,a,name,col]]of panels.entries()){
   const x=72+600*i;
   rect(x,268,576,568,panel,17);
   text(name,x+26,325,35,col,700,364);
   tag("STEP "+a.step,x+550,323,grey,"right",146);
   const img=await raw(r,a);
   g.save();g.beginPath();g.roundRect(x+28,355,520,337,9);g.clip();
   g.drawImage(img,44,87,168,108.88,x+28,355,520,337);g.restore();
   text(a.choice==="carry"?"Carry to target":"Return to source",x+288,752,36,white,700,510,"center");
   const reason=i===2?"Same five cookies, still misaligned":"Edge deviation 14 px   /   threshold 16 px";
   text(reason,x+288,800,26,grey,500,526,"center");
 }
 const summary=methods.map((m,i)=>names[m]+"   "+(group[i].score??"stop")+(group[i].score===null?"":"/10")).join("      ·      ");
 const note="All three alternatives spill cookie 41. Skydive returns the C load twice and fills both rows from A with no spills.";
 end(summary,note,"diagnosis");
}
function matrix(){
 const titles={lean:"Tilt and shift",slide:"Sideways slip",reverse:"Reverse tilt",shift:"Off-center shift",edge:"Outer tilt",offset:"Offset tilt"};
 const centers=[732,1044,1356,1675];
 start("CASE REVIEW   /   SCHEDULED SECOND FAULTS","When did a return lead to a full target?",
  "Each cell pairs the decision on the third lift with the final score out of 10. Green marks an official success.");
 tag("SEED",92,302);tag("FAULT",237,302);
 methods.forEach((m,i)=>text(names[m],centers[i],302,30,white,600,300,"center"));
 function draw(study,c,y){
   rect(72,y,1776,80,panel,9);
   tag(String(c.seed),92,y+49,white);
   text(titles[c.profile],237,y+49,26,white,500,300);
   methods.forEach((m,i)=>{
     const r=study.trials.find(r=>r.seed===c.seed&&r.profile===c.profile&&r.method===m);
     const decision=!r.exposed?"Skipped":r.third_choice==="return"?(r.override?"Return":"Timeout"):"Carry";
     if(decision==="Timeout")assert(r.attempts[2].approved_veto&&r.executed_returns<r.returns);
     const a=r.success?green:decision==="Carry"?grey:gold;
     text(decision,centers[i]-109,y+49,26,a,600,175);
     text(String(r.score??"–"),centers[i]+100,y+49,30,r.success?green:white,700,66,"right","Menlo");
   });
 }
 const cases=data.cases.filter(c=>c.condition==="double");
 cases.forEach((c,i)=>draw(data,c,326+i*87));
 text("Skipped means the arm skipped the replacement. Timeout means the requested return did not complete.",72,1017,29,grey,500);
 fs.writeFileSync(join(dst,"cases.png"),canvas.toBuffer("image/png"));
}
(async()=>{if(!preview)rates();matrix();await diagnosis();})().catch(e=>{console.error(e);process.exitCode=1});
