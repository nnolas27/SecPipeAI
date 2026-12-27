// Adapter only. Original stability-sim is a separate, unmodified checkout.
// Node 24+ executes its TypeScript source with built-in type stripping.
// No dependency install, browser automation, or remote simulation is needed.
import {readFileSync} from 'node:fs';
import {registerHooks} from 'node:module';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import {execFileSync} from 'node:child_process';

const [rootArg, fixtureArg] = process.argv.slice(2);
if (!rootArg || !fixtureArg) throw new Error('usage: node stability-adapter.mjs ROOT CASES.json');
const root = resolve(rootArg);
const rootURL = pathToFileURL(root + '/').href;
const revision = execFileSync('git',['-C',root,'rev-parse','HEAD'],{encoding:'utf8'}).trim();
const dirty = execFileSync('git',['-C',root,'status','--porcelain'],{encoding:'utf8'}).trim();
if (revision !== '9c7a811801037fcee2dc49e6c602af1837ad50f5' || dirty)
  throw new Error('expected clean pinned comparator revision');
registerHooks({resolve(specifier,context,nextResolve) {
  // The upstream Vite build resolves extensionless TypeScript imports.
  // Restrict this compatibility hook to relative imports in the pinned checkout.
  if (context.parentURL?.startsWith(rootURL) && /^\.\.?\//.test(specifier) && !/\.[cm]?[jt]sx?$/.test(specifier))
    return nextResolve(specifier + '.ts',context);
  return nextResolve(specifier,context);
}});
const {SimulationEngine} = await import(rootURL+'src/engine/simulation-engine.ts');
const {Server} = await import(rootURL+'src/engine/components/server.ts');
const {Queue} = await import(rootURL+'src/engine/components/queue.ts');
const {Client} = await import(rootURL+'src/engine/components/client.ts');
const {FailureInjector} = await import(rootURL+'src/engine/failure-injector.ts');
const source=readFileSync(fixtureArg,'utf8');
if(source.length>100_000)throw new Error('fixture exceeds input bound');
const cases=JSON.parse(source);
const integer=(x,min,max)=>Number.isInteger(x)&&x>=min&&x<=max;
if(!Array.isArray(cases)||cases.length<1||cases.length>16)throw new Error('invalid bounded case count');
for(const c of cases){
  if(!c||typeof c.id!=='string'||c.id.length>80||!integer(c.workers,1,16)||!integer(c.queue_limit,0,64)||
     !integer(c.service_ticks,1,30)||!integer(c.slow_ticks,c.service_ticks,30)||
     !integer(c.fault_start,1,39)||!integer(c.fault_end,c.fault_start+1,40)||!integer(c.deadline,1,60)||
     !Array.isArray(c.bursts)||c.bursts.length<1||c.bursts.length>16||
     c.bursts.some(b=>!Array.isArray(b)||b.length!==2||!integer(b[0],0,39)||!integer(b[1],1,64))||
     c.bursts.reduce((sum,b)=>sum+b[1],0)>128)
    throw new Error('invalid bounded case parameters');
}

function run(c) {
  const clients=c.bursts.map(([atTime,count],i)=>new Client('c'+i,{
    trafficPattern:{type:'burst',atTime,count},retryStrategy:{type:'none'},targetComponentId:'queue',timeout:c.deadline,
  }));
  const queue=new Queue('queue',{maxCapacity:c.workers+c.queue_limit,maxConcurrency:c.workers,ordering:'fifo'});
  const server=new Server('server',{concurrencyLimit:c.workers,
    serviceTimeDistribution:{type:'uniform',min:c.service_ticks,max:c.service_ticks}});
  const connections=clients.map(x=>({id:x.id+'-q',sourceId:x.id,targetId:'queue'}));
  connections.push({id:'q-s',sourceId:'queue',targetId:'server'});
  const components=[...clients,queue,server];
  const fail=c.slow_ticks===c.service_ticks?[]:[{type:'latency-spike',targetId:'server',
    triggerTime:c.fault_start,duration:c.fault_end-c.fault_start,factor:c.slow_ticks/c.service_ticks}];
  const config={schemaVersion:1,name:c.id,endTime:200,metricsWindowSize:200,failureScenarios:fail,seed:42};
  const engine=new SimulationEngine(components,connections,config);
  const injector=new FailureInjector();
  engine.setFailureInjector(injector);
  injector.scheduleFailures(fail,e=>engine.scheduleEvent(e),()=>engine.nextId());
  const context={get currentTime(){return engine.currentTime},scheduleEvent:e=>engine.scheduleEvent(e),
    getComponent:id=>components.find(x=>x.id===id),
    getDownstream:id=>connections.filter(x=>x.sourceId===id).map(x=>x.targetId),
    random:()=>engine.getRng().random(),nextId:()=>engine.nextId(),
    recordMetric:(id,name,value,time)=>engine.getMetrics().record(id,name,value,time)};
  for(const client of clients) for(const event of client.generateInitialEvents(context)) engine.scheduleEvent(event);
  engine.run();
  const metrics=clients.map(x=>x.getMetrics());
  const completed=metrics.reduce((sum,x)=>sum+x.completedCount,0);
  // Stability Sim's late responses can still record latency; only latencies
  // strictly shorter than the timeout are matched. Equality is a separate boundary.
  const latencies=clients.flatMap(x=>engine.getMetrics().getTimeSeries(x.id,'latency'))
    .map(x=>x.value).filter(x=>x<c.deadline).sort((a,b)=>a-b);
  return {id:c.id,completed,queue_rejected:queue.getMetrics().totalRejected,
    p95:latencies.length?latencies[Math.ceil(.95*latencies.length)-1]:null,
    comparable_latency_count:latencies.length,failed:metrics.reduce((sum,x)=>sum+x.failedCount,0),
    timed_out:metrics.reduce((sum,x)=>sum+x.timedOutCount,0)};
}
console.log(JSON.stringify({revision,node:process.versions.node,results:cases.map(run)},null,2));
