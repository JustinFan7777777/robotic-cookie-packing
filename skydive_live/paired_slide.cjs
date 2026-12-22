/** Render the paired success rates and a three-frame explanation of seed 20020. */
const {createCanvas, loadImage} = require("@napi-rs/canvas");
const fs = require("node:fs");
const {join} = require("node:path");
const assert = require("node:assert/strict");
const dir=process.argv[2];
const {stress,runs,comparisons}=JSON.parse(fs.readFileSync(join(dir,"comparison.json")));
const demo=runs.find(r=>r.method==="skydive"&&r.seed===20020&&r.condition==="stress");
assert.deepEqual(demo.actions,["B","return","B","return","C","carry","D","carry"]);
const canvas=createCanvas(1920,1080),ctx=canvas.getContext("2d");
const bg="#09161c", panel="#172931", ink="#f3f8fa", muted="#b0c3cf";
const gold="#ffbc86", blue="#aac6ff", green="#79edc6";
function txt(s,x,y,size,color=ink,bold=600,font="Arial",align="left",width=1780){
  ctx.font=bold+" "+size+"px "+font;ctx.textAlign=align;ctx.fillStyle=color;
  assert(ctx.measureText(String(s)).width<=width,String(s));ctx.fillText(String(s),x,y);
}
function label(s,x,y,color=muted,align="left"){txt(s,x,y,23,color,600,"Menlo",align)}
function box(x,y,w,h,color,r=0){ctx.beginPath();ctx.roundRect(x,y,w,h,r);ctx.fillStyle=color;ctx.fill()}
async function main(){
  box(0,0,1920,1080,bg);
  label("A3   /   VISUAL GRASP RECOVERY",64,64,green);
  label("MUJOCO    •    4 PAIRED SEEDS    •    1 INJECTED FAULT PER RUN",1856,64,muted,"right");
  txt("Can a visual check rescue a failed transfer?",62,163,78);
  txt("The contact check accepts five cookies. One is tilted 50° and shifted 18 mm on the first lift.",65,226,36,muted,400);
  box(64,292,946,550,panel,24);
  txt("Task success",100,360,44);
  label("MEAN STEPS",970,357,muted,"right");
  for (const [i,[m,name,color]] of [["direct","V1 direct",gold],["rule","RGB rule",blue],["skydive","Skydive",green]].entries()){
    const a=stress[m], y=455+120*i;
    assert.equal(a.n,4);
    txt(name,100,y,36,color,700);
    for(let k=0;k<4;k++){
      const tests=runs.filter(r=>r.condition==="stress"&&r.method===m);
      const pass=tests[k].success,x=330+k*67;
      box(x,y-36,52,44,"#31434d",8);
      if(pass)box(x,y-36,52,44,color,8);
      if(pass){
        ctx.beginPath();ctx.strokeStyle=bg;ctx.lineWidth=5;ctx.lineCap="round";
        ctx.moveTo(x+14,y-14);ctx.lineTo(x+23,y-5);ctx.lineTo(x+39,y-23);ctx.stroke();
      }else txt("×",x+26,y-2,34,color,700,"Arial","center");
    }
    txt(a.successes+"/4",618,y,38);
    txt(Math.round(a.rate*100)+"%",802,y,34,color,600,"Arial","right");
    txt(a.mean_steps.toFixed(2),968,y,34,ink,600,"Arial","right");
  }
  box(100,751,868,2,"#3a4d56");
  const n=m=>stress[m].contained_successes;
  txt("Also require no spills    "+[n("direct"),n("rule"),n("skydive")].map(x=>x+"/4").join("    •    "),100,805,30,muted,600);
  label("SKYDIVE    /    SEED 20020    /    LEFT WRIST",1052,330,green);
  for(const [i,[caption,action]] of [["Tilted","Return B"],["Still offset","Return B"],["New batch","Carry C"]].entries()){
    const x=1052+i*275;
    const img=await loadImage(join(dir,"..",demo.run,"decision-0"+(2+i*2)+"-wrist.jpg"));
    ctx.save();ctx.beginPath();ctx.roundRect(x,368,253,253,14);ctx.clip();
    ctx.drawImage(img,64,64,128,128,x,368,253,253);ctx.restore();
    txt(caption,x+126,670,30,muted,400,"Arial","center",252);
    txt(action,x+126,720,38,i===2?green:gold,700,"Arial","center",252);
  }
  txt("The arm regrasped the original five, then switched",1052,791,31,ink,500,"Arial","left",805);
  txt("columns. Other cookies filled the target tray.",1052,832,31,ink,500,"Arial","left",805);
  box(64,882,1792,2,"#385057");
  const pair=comparisons.skydive_vs_rule;
  txt("Skydive vs RGB rule      "+pair.win+" wins     /     "+pair.tie+" ties     /     "+pair.loss+" losses",64,957,45,ink,700);
  txt("One run per method and seed. Success uses the course target. The spill check is exploratory. Clean control excluded.",65,1025,29,muted,400);
  fs.writeFileSync(join(dir,"results.png"),canvas.toBuffer("image/png"));
}
main().catch(e=>{console.error(e);process.exitCode=1});
