"""Isaac Sim 5.1 adapters. Import only AFTER SimulationApp/AppLauncher starts.

Root poses are written only by reset(). Every step actuates wheel/joint targets.
Go2 observation/action construction is delegated to the frozen official task.
"""
from pathlib import Path
import math
import os
import numpy as np
from .types import Observation, RobotProfile
from .localization import StanceOdometry


ASSET_ROOT='https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1'
JETBOT=os.environ.get('MESHNAV_JETBOT_USD',ASSET_ROOT+'/Isaac/Robots/NVIDIA/Jetbot/jetbot.usd')
GO2=os.environ.get('MESHNAV_GO2_USD',ASSET_ROOT+'/Isaac/IsaacLab/Robots/Unitree/Go2/go2.usd')


def yaw_quaternion(yaw): return np.array([math.cos(yaw/2),0.,0.,math.sin(yaw/2)])


def yaw_from_quaternion(q):
    w,x,y,z=q
    return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))


def contact_kind(robot_collider,support_surface):
    foot=any(s in robot_collider.lower() for s in ['wheel','foot','caster_ball_front','caster_ball_back'])
    return 'terrain_support' if foot and support_surface else 'wheel_foot_obstacle' if foot else 'body_collision'


def external_hit_distance(hit,robot_prefix):
    """Accept both PhysX binding objects and dictionary hit representations."""
    def value(name,alternate=None):
        if isinstance(hit,dict):return hit.get(name,hit.get(alternate))
        return getattr(hit,name,getattr(hit,alternate,None) if alternate else None)
    def path(v):
        if v is None:raise ValueError('PhysX hit has no collider identity')
        if isinstance(v,(int,np.integer)):
            from pxr import PhysicsSchemaTools
            return str(PhysicsSchemaTools.intToSdfPath(int(v)))
        return str(v)
    body=path(value('rigid_body','rigidBody'));collider=path(value('collision'))
    if body.startswith(robot_prefix) or collider.startswith(robot_prefix):return None
    distance=float(value('distance'))
    if not math.isfinite(distance) or distance<0:raise ValueError('Invalid physics hit distance')
    return distance


def quaternion_matrix(q):
    w,x,y,z=np.asarray(q)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def apply_control_profile(sim,path):
    import json
    record=json.loads(Path(path).read_text())
    if any(record[k]!=getattr(sim.profile,k) for k in ['model_hash','controller_hash']):
        raise ValueError('Measured control profile uses another robot/controller')
    limits=record.get('navigation_limits',{})
    if not limits.get('verified') or not limits.get('evidence_digest'):raise ValueError('No measured control evidence')
    if not 0<float(limits['linear_min'])<=float(limits['linear_max'])<=1.:raise ValueError('Invalid physical command limits')
    sim.profile.navigation_limits=dict(limits)


class PhysicsSensors:
    def __init__(self,robot_prefix,oracle=True):
        import omni.physx
        self.robot_prefix=robot_prefix; self.oracle=oracle; self.time=0.
        self.angles=np.linspace(-math.pi,math.pi,180,endpoint=False); self.max_range=6.
        self.query=omni.physx.get_physx_scene_query_interface()
        self.contacts={'body_collision':False,'wheel_foot_obstacle':False,'fall':False,'support_contacts':0}
        self.contact_events=[]; self.truth_trajectory=[]; self.last_foot=None; self.leg_odom=StanceOdometry()
        self.subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._contacts)
        self.event_scheduler=None; self.event_log=[]; self.props={}; self.elevator=None
        self.record_camera=None; self.video_writer=None
        self.observation_camera=None; self.rgbd=None; self.observation_index=0
        self.software_camera=None
        self.reset_pose_writes=0; self.execution_pose_writes=0; self.margin_violation_steps=0

    def enable_video(self,path,eye=(5.,-7.,7.),target=(0.,0.,0.)):
        from isaacsim.sensors.camera import Camera
        from isaacsim.core.utils.viewports import set_camera_view
        import imageio.v2 as imageio
        self.record_camera=Camera(prim_path='/World/RecordCamera',resolution=(640,480),frequency=10)
        self.record_camera.initialize()
        set_camera_view(eye=np.asarray(eye),target=np.asarray(target),camera_prim_path='/World/RecordCamera')
        self.video_writer=imageio.get_writer(str(path),fps=10,codec='libx264',quality=7)

    def capture_frame(self):
        if self.record_camera is None: return
        frame=self.record_camera.get_rgba()
        if frame is not None and np.asarray(frame).ndim==3 and frame.shape[0]:
            self.video_writer.append_data(np.asarray(frame)[...,:3].astype(np.uint8))

    def close_video(self):
        if self.video_writer: self.video_writer.close(); self.video_writer=None

    def enable_rgbd(self, artifact_dir=None, software=False):
        self.rgbd_artifacts=Path(artifact_dir) if artifact_dir else None
        if self.rgbd_artifacts is not None:
            self.rgbd_artifacts.mkdir(parents=True,exist_ok=True)
        # Optical convention is right/down/forward. USD uses right/up/back.
        optical=np.array([[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
        offset=np.array([.08,0.,.22])
        self.base_from_camera=np.eye(4)
        self.base_from_camera[:3,:3]=optical
        self.base_from_camera[:3,3]=offset+[0.,0.,self.nominal_z]
        if software:
            from .software_camera import SoftwareSceneCamera
            self.software_camera=SoftwareSceneCamera(self,offset,optical)
        else:
            from isaacsim.sensors.camera import Camera
            from scipy.spatial.transform import Rotation
            self.observation_camera=Camera(prim_path=self.robot_prefix+'/NavigationCamera',
                                           resolution=(640,480),frequency=10)
            self.observation_camera.initialize()
            self.observation_camera.add_distance_to_image_plane_to_frame()
            q=np.roll(Rotation.from_matrix(optical@np.diag([1.,-1.,-1.])).as_quat(),1)
            self.observation_camera.set_local_pose(translation=offset,orientation=q,camera_axes='usd')
            self.world.render()
        self.capture_rgbd(force=True)

    def capture_rgbd(self, force=False):
        if (self.observation_camera is None and self.software_camera is None) or (
                not force and self.rgbd is not None and self.time-self.rgbd.time < .19):
            return
        from .semantic_sensors import RGBDFrame
        if self.software_camera is not None:
            rgb,depth=self.software_camera.capture()
            intrinsics=self.software_camera.intrinsics
        else:
            frame=self.observation_camera.get_current_frame()
            rgba=self.observation_camera.get_rgba()
            depth=frame.get('distance_to_image_plane')
            if rgba is None or depth is None or np.ndim(rgba)!=3 or np.shape(rgba)[:2]!=np.shape(depth):
                return
            rgb,depth=np.asarray(rgba)[...,:3].copy(),np.asarray(depth).copy()
            intrinsics=np.asarray(self.observation_camera.get_intrinsics_matrix()).copy()
        self.observation_index += 1
        ident=f'rgbd-{self.observation_index:06d}'
        self.rgbd=RGBDFrame(ident,self.time,rgb,depth,intrinsics,self.base_from_camera.copy())
        if self.rgbd_artifacts is not None:
            np.savez_compressed(self.rgbd_artifacts/(ident+'.npz'), rgb=rgb, depth=depth, timestamp=self.time,
                                intrinsics=self.rgbd.intrinsics, base_from_camera=self.base_from_camera)

    def configure_events(self,events):
        from .dynamics import EventScheduler
        from pxr import UsdPhysics
        for cube,_ in self.props.values():
            UsdPhysics.CollisionAPI(cube.GetPrim()).GetCollisionEnabledAttr().Set(False)
            cube.CreateVisibilityAttr('invisible')
        self.event_scheduler=EventScheduler(events);self.event_log=[]

    def _kinematic_box(self,name,position,size):
        from pxr import UsdGeom,UsdPhysics,PhysxSchema,Gf,Sdf
        path='/World/Dynamic/'+name
        existing=self.stage.GetPrimAtPath(path)
        if existing and existing.HasAPI(UsdPhysics.RigidBodyAPI):
            # GPU PhysX/contact tensors require rigid bodies to exist at scene
            # initialization. Bind the pre-spawned Lab asset without recreating it.
            ops=UsdGeom.Xformable(existing).GetOrderedXformOps()
            translation=next(op for op in ops if op.GetOpType()==UsdGeom.XformOp.TypeTranslate)
            self.props[name]=(UsdGeom.Xform(existing),translation)
            from pxr import Usd
            for prim in Usd.PrimRange(existing):
                if prim.HasAPI(UsdPhysics.CollisionAPI):prim.CreateAttribute('meshnav:support_surface',Sdf.ValueTypeNames.Bool).Set(name=='elevator_platform')
            return
        cube=UsdGeom.Cube.Define(self.stage,path); cube.CreateSizeAttr(1.)
        xform=UsdGeom.Xformable(cube); xform.ClearXformOpOrder()
        translation=xform.AddTranslateOp(); translation.Set(Gf.Vec3d(*position))
        xform.AddScaleOp().Set(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        body=UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim()); body.CreateKinematicEnabledAttr(True)
        mass=UsdPhysics.MassAPI.Apply(cube.GetPrim()); mass.CreateMassAttr(1000.)
        cube.CreateDisplayColorAttr([Gf.Vec3f(.8,.25,.1)])
        cube.GetPrim().CreateAttribute('meshnav:support_surface',Sdf.ValueTypeNames.Bool).Set(name=='elevator_platform')
        self.props[name]=(cube,translation)

    def apply_event(self,event):
        from pxr import Gf,UsdPhysics,UsdGeom,Usd
        if event.id not in self.props:
            if event.action=='remove': return
            self._kinematic_box(event.id,event.position,event.size)
        cube,translation=self.props[event.id]
        if event.action=='remove':
            UsdPhysics.CollisionAPI(cube.GetPrim()).GetCollisionEnabledAttr().Set(False)
            cube.CreateVisibilityAttr('invisible')
        elif event.action in {'appear','move','close'}:
            # A rigid-body ID can be reused between episodes. Its old scale is
            # not the next event's geometry (e.g. a small box vs a goal-covering
            # wall). Update and audit size before enabling its collision shape.
            prim=cube.GetPrim()
            if not prim.IsA(UsdGeom.Cube):raise ValueError('Scripted box event requires a cube collider')
            cube_schema=UsdGeom.Cube(prim);cube_schema.CreateSizeAttr(1.)
            transform=UsdGeom.Xformable(prim)
            scale=next((op for op in transform.GetOrderedXformOps() if op.GetOpType()==UsdGeom.XformOp.TypeScale),None)
            if scale is None:scale=transform.AddScaleOp()
            scale.Set(Gf.Vec3f(*event.size))
            UsdPhysics.CollisionAPI(cube.GetPrim()).GetCollisionEnabledAttr().Set(True)
            cube.CreateVisibilityAttr('inherited')
            translation.Set(Gf.Vec3d(*event.position))
        else: raise ValueError('Unknown physical event')
        bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_],useExtentsHint=False).ComputeWorldBound(cube.GetPrim()).ComputeAlignedRange()
        lo,hi=np.asarray(bounds.GetMin()),np.asarray(bounds.GetMax())
        if event.action!='remove' and (not np.allclose(hi-lo,event.size,atol=1e-5) or not np.allclose((hi+lo)/2,event.position,atol=1e-5)):
            raise RuntimeError('Authored event collision box differs from fixed manifest')
        self.event_log.append({'time':self.time,'id':event.id,'action':event.action,
            'requested_size':event.size,'usd_world_min':lo.tolist(),'usd_world_max':hi.tolist(),
            'geometry_audit':'authored_collision_box_matches_event'})
        markers=self.stage.GetPrimAtPath('/World/Scene/VerificationMarkers')
        if markers:
            for marker in markers.GetChildren():
                if marker.GetCustomDataByKey('verificationEntity')!=event.id:
                    continue
                imageable=UsdGeom.Imageable(marker)
                if event.action=='remove':
                    imageable.MakeInvisible()
                else:
                    imageable.MakeVisible()
                    op=UsdGeom.Xformable(marker).GetOrderedXformOps()[0]
                    matrix=op.Get()
                    matrix.SetTranslateOnly(Gf.Vec3d(event.position[0]-event.size[0]/2-.003,
                                                      event.position[1],event.position[2]+.03))
                    op.Set(matrix)

    def install_elevator(self,center=(-2.,2.8),lower=0.,upper=.8):
        from .multifloor import ElevatorController
        self.elevator_center=np.asarray(center)
        self._kinematic_box('elevator_platform',[*center,lower-.05],[1.4,1.4,.1])
        self._kinematic_box('elevator_door',[center[0]+.7,center[1],lower+.5],[.05,1.4,1.])
        self.elevator=ElevatorController(self,lower,upper)

    def set_elevator_actuators(self,z,door_open):
        from pxr import Gf
        x,y=self.elevator_center
        self.props['elevator_platform'][1].Set(Gf.Vec3d(x,y,z-.05))
        self.props['elevator_door'][1].Set(Gf.Vec3d(x+.7,y+door_open*1.5,z+.5))

    def physics_events(self,dt,position):
        if self.event_scheduler: self.event_scheduler.apply(self.time,self)
        if self.elevator:
            delta=np.asarray(position[:2])-self.elevator_center
            inside=bool(abs(delta[0])<.5 and abs(delta[1])<.5)
            doorway_clear=bool(abs(delta[0]-.7)>.25 or abs(delta[1])>.85)
            self.elevator.update(self.time,dt,inside,doorway_clear)

    def _contacts(self,headers,data):
        from pxr import PhysicsSchemaTools
        for header in headers:
            if header.num_contact_data==0: continue  # contact-end notifications are not impacts
            p0=str(PhysicsSchemaTools.intToSdfPath(header.actor0)); p1=str(PhysicsSchemaTools.intToSdfPath(header.actor1))
            if not (p0.startswith(self.robot_prefix) or p1.startswith(self.robot_prefix)): continue
            robot=p0 if p0.startswith(self.robot_prefix) else p1
            other=p1 if robot==p0 else p0
            collider=str(PhysicsSchemaTools.intToSdfPath(header.collider0 if robot==p0 else header.collider1))
            other_collider=str(PhysicsSchemaTools.intToSdfPath(header.collider1 if robot==p0 else header.collider0))
            if other.startswith(self.robot_prefix): continue
            normal_support=False
            for item in data[header.contact_data_offset:header.contact_data_offset+header.num_contact_data]:
                normal=np.asarray(item.normal)
                if abs(normal[2])>.7: normal_support=True
            other_prim=self.stage.GetPrimAtPath(other_collider)
            support_attr=other_prim.GetAttribute('meshnav:support_surface') if other_prim else None
            # Legacy exported scenes predate the support tag: upward wheel
            # contacts retain their original classification for old evidence.
            known_support=bool(support_attr.Get()) if support_attr and support_attr.HasAuthoredValueOpinion() else normal_support
            kind=contact_kind(collider,known_support);support=kind=='terrain_support'
            self.contacts['support_contacts']+=int(support)
            self.contacts['body_collision']|=kind=='body_collision'
            self.contacts['wheel_foot_obstacle']|=kind=='wheel_foot_obstacle'
            self.contact_events.append({'time':self.time,'robot_body':robot,'robot_collider':collider,'other_body':other,'normal_support':normal_support,'support':support,'kind':kind})

    def scan(self,position,yaw,heights):
        ranges=np.full(len(self.angles),self.max_range)
        for i,angle in enumerate(self.angles):
            direction=(math.cos(yaw+angle),math.sin(yaw+angle),0.)
            for height in heights:
                origin=(float(position[0]),float(position[1]),float(height))
                distances=[]; errors=[]
                def report(hit):
                    try:
                        distance=external_hit_distance(hit,self.robot_prefix)
                        if distance is not None:distances.append(distance)
                    except Exception as exc: errors.append(str(exc))
                    return True
                self.query.raycast_all(origin,direction,self.max_range,report)
                if errors: raise RuntimeError('PhysX range sensor invalid: '+errors[0])
                if distances: ranges[i]=min(ranges[i],min(distances))
        return ranges

    def reset_contacts(self): self.contacts={'body_collision':False,'wheel_foot_obstacle':False,'fall':False,'support_contacts':0}

    def measure_profile(self,stage,asset,controller,nominal_position,mass,privileged=False,body_poses=None,root_pose=None):
        from pxr import Usd,UsdGeom,UsdPhysics
        cache=UsdGeom.BBoxCache(0,[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy,UsdGeom.Tokens.guide],useExtentsHint=False)
        minima=[]; maxima=[]; collision_paths=[]
        for prim in Usd.PrimRange(stage.GetPrimAtPath(self.robot_prefix),Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                parent=prim
                while parent and str(parent.GetPath()) not in (body_poses or {}) and parent.GetPath()!=stage.GetPrimAtPath(self.robot_prefix).GetPath():parent=parent.GetParent()
                dynamic=body_poses is not None and str(parent.GetPath()) in body_poses
                bounds=cache.ComputeRelativeBound(prim,parent if dynamic else stage.GetPrimAtPath(self.robot_prefix)).ComputeAlignedBox()
                if not bounds.IsEmpty():
                    lo,hi=np.asarray(bounds.GetMin()),np.asarray(bounds.GetMax())
                    if dynamic:
                        import itertools
                        corners=np.asarray(list(itertools.product(*zip(lo,hi))))
                        position,quat=body_poses[str(parent.GetPath())]
                        world=corners@quaternion_matrix(quat).T+position
                        local=(world-root_pose[0])@quaternion_matrix(root_pose[1])
                        lo,hi=local.min(0),local.max(0)
                    minima.append(lo);maxima.append(hi);collision_paths.append(str(prim.GetPath()))
        if not minima: raise RuntimeError('No robot collision meshes; cannot invent dimensions')
        lo=np.min(minima,0); hi=np.max(maxima,0)
        from .types import digest
        from .bundle import file_hash
        asset_hash=file_hash(asset) if Path(asset).is_file() else None
        profile=RobotProfile('go2' if privileged else 'jetbot',asset,controller,
            [[float(lo[0]),float(lo[1])],[float(hi[0]),float(lo[1])],[float(hi[0]),float(hi[1])],[float(lo[0]),float(hi[1])]],
            float(hi[2]-lo[2]),.002,digest({'asset':asset,'asset_sha256':asset_hash,'collision_paths':collision_paths}),
            float(mass),privileged_low_level_state=privileged)
        return profile,{'local_min':lo.tolist(),'local_max':hi.tolist(),'collision_prims':collision_paths,
                        'asset_sha256':asset_hash,'envelope':'circumscribed measured collision AABB at nominal stance',
                        'transforms':'runtime_articulation_body_poses' if body_poses is not None else 'authored_USD_transforms',
                        'nominal_base_ground_offset':float(-lo[2])}

    def truth_metrics(self):
        path=sum(np.linalg.norm(np.asarray(a['xyz'])-b['xyz']) for a,b in zip(self.truth_trajectory,self.truth_trajectory[1:]))
        return {'actual_path_m':float(path),'physical_steps':len(self.truth_trajectory),
                'contact_events':self.contact_events,'root_pose_writes_after_reset':self.execution_pose_writes,
                'applied_dynamic_events':self.event_log,
                'initialization_pose_writes':self.reset_pose_writes,'measured_envelope_margin_violation_observations':self.margin_violation_steps}


class JetbotAdapter(PhysicsSensors):
    def __init__(self,usd,app,oracle=True,physics_dt=1/120,nav_dt=.1,initial_pose=None):
        # Import the installed official classes without enabling its GUI/viewport
        # extension. Their source and controller hash remain unchanged.
        import importlib.util
        import sys
        root=Path(os.environ['ISAAC_PATH'])/'exts/isaacsim.robot.wheeled_robots/isaacsim/robot/wheeled_robots'
        def official_class(relative,name):
            module_name='_meshnav_official_'+name
            if module_name not in sys.modules:
                spec=importlib.util.spec_from_file_location(module_name,root/relative)
                module=importlib.util.module_from_spec(spec); sys.modules[module_name]=module
                spec.loader.exec_module(module)
            return getattr(sys.modules[module_name],name)
        WheeledRobot=official_class('robots/wheeled_robot.py','WheeledRobot')
        DifferentialController=official_class('controllers/differential_controller.py','DifferentialController')
        from isaacsim.core.api import World
        from isaacsim.core.utils.stage import add_reference_to_stage,get_current_stage
        from pxr import PhysxSchema,Usd,UsdPhysics
        self.app=app; self.world=World(stage_units_in_meters=1.,physics_dt=physics_dt,rendering_dt=1/30)
        add_reference_to_stage(str(usd),'/World/Scene')
        initial_pose=initial_pose or [-2.,-2.,0.,0.]
        self.robot=self.world.scene.add(WheeledRobot(prim_path='/World/Robot',name='jetbot',
            wheel_dof_names=['left_wheel_joint','right_wheel_joint'],create_robot=True,usd_path=JETBOT,
            position=np.array([initial_pose[0],initial_pose[1],initial_pose[3]+.1]),orientation=yaw_quaternion(initial_pose[2])))
        self.world.reset(); self.stage=get_current_stage()
        from .asset_geometry import wheel_geometry
        self.drive_geometry=wheel_geometry(self.stage,'/World/Robot')
        self.controller=DifferentialController(name='diffdrive',wheel_radius=self.drive_geometry['wheel_radius_m'],
            wheel_base=self.drive_geometry['wheel_base_m'],max_linear_speed=.4,max_angular_speed=1.2)
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath('/World/Robot')):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI): PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        self.dt=physics_dt; self.steps_per_nav=round(nav_dt/physics_dt)
        self.wheel_ids=[self.robot.get_dof_index(n) for n in ['left_wheel_joint','right_wheel_joint']]
        super().__init__('/World/Robot',oracle)
        self.profile=None; self.nominal_z=.06

    def reset(self,pose):
        self.world.reset()
        self.rgbd=None
        floor_z=pose[3] if len(pose)>3 else 0.
        self.robot.set_world_pose(np.array([pose[0],pose[1],floor_z+self.nominal_z]),yaw_quaternion(pose[2]))
        self.reset_pose_writes+=1; self.margin_violation_steps=0
        self.robot.set_linear_velocity(np.zeros(3)); self.robot.set_angular_velocity(np.zeros(3))
        self.robot.apply_wheel_actions(self.controller.forward(command=[0.,0.]))
        for _ in range(120): self.world.step(render=False)
        self.time=0.; self.reset_contacts(); self.truth_trajectory=[]; self.contact_events=[]
        if self.profile is None:
            position,_=self.robot.get_world_pose()
            masses=self.robot._articulation_view.get_body_masses()
            self.profile,self.profile_evidence=self.measure_profile(self.stage,JETBOT,'official_DifferentialController',position,float(np.asarray(masses).sum()))
            inertias=self.robot._articulation_view.get_body_inertias()
            self.profile.body_inertias={'simulator_inertias_kg_m2':np.asarray(inertias).tolist(),'body_masses_kg':np.asarray(masses).tolist()}
            self.profile.drive_geometry=self.drive_geometry
            import inspect
            from .bundle import file_hash
            self.profile.controller_hash=file_hash(inspect.getfile(type(self.controller)))
            self.nominal_z=self.profile_evidence['nominal_base_ground_offset']+.005
        if self.observation_camera is not None:
            self.world.render()
        self.capture_rgbd(force=True)
        return self.observe()

    def observe(self):
        position,q=self.robot.get_world_pose(); yaw=yaw_from_quaternion(q)
        angular=self.robot.get_angular_velocity(); rates=self.robot.get_joint_velocities()[self.wheel_ids]
        up=1-2*(q[1]*q[1]+q[2]*q[2]); self.contacts['fall']=bool(up<.5)
        floor_z=position[2]-self.nominal_z
        height=self.profile.height if self.profile is not None else .14
        heights=floor_z+np.linspace(.03,max(.04,height-.005),3)
        scan=self.scan(position,yaw,heights)
        self.margin_violation_steps+=int(self.profile is not None and scan.min()<self.profile.radius+self.profile.margin)
        return Observation(self.time,tuple(map(float,rates)),float(angular[2]),self.angles,
            scan,self.max_range,dict(self.contacts),
            np.array([position[0],position[1],yaw]) if self.oracle else None, rgbd=self.rgbd)

    def step(self,linear,angular):
        self.reset_contacts()
        self.robot.apply_wheel_actions(self.controller.forward(command=[linear,angular]))
        for _ in range(self.steps_per_nav):
            self.physics_events(self.dt,self.robot.get_world_pose()[0])
            self.world.step(render=self.record_camera is not None); self.time+=self.dt
            position,_=self.robot.get_world_pose()
            self.truth_trajectory.append({'time':self.time,'xyz':position.tolist(),'command':[linear,angular]})
        self.capture_frame()
        if self.observation_camera is not None and (self.rgbd is None or self.time-self.rgbd.time >= .19):
            self.world.render()
        self.capture_rgbd()
        return self.observe()

    def close(self): self.close_video(); self.world.stop(); self.subscription=None


class Go2Adapter(PhysicsSensors):
    def __init__(self,usd,checkpoint,app,oracle=True,device='cuda:0',initial_pose=None):
        import torch
        import gymnasium as gym
        import isaaclab_tasks
        from isaaclab_tasks.utils import parse_env_cfg,load_cfg_from_registry
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from rsl_rl.runners import OnPolicyRunner
        from isaacsim.core.utils.stage import get_current_stage
        task='Isaac-Velocity-Rough-Unitree-Go2-Play-v0'
        cfg=parse_env_cfg(task,device=device,num_envs=1,use_fabric=False)
        cfg.seed=0
        cfg.scene.robot.spawn.usd_path=GO2
        from pxr import Usd
        import json
        source_stage=Usd.Stage.Open(str(usd));attr=source_stage.GetDefaultPrim().GetAttribute('meshnav:elevator_configuration')
        self.elevator_configuration=json.loads(attr.Get()) if attr and attr.HasAuthoredValueOpinion() else None
        if self.elevator_configuration:
            import isaaclab.sim as sim_utils
            from isaaclab.assets import AssetBaseCfg
            x,y=self.elevator_configuration['center'];z=self.elevator_configuration['lower']
            for name,pos,size in [('elevator_platform',(x,y,z-.05),(1.4,1.4,.1)),('elevator_door',(x+.7,y,z+.5),(.05,1.4,1.))]:
                setattr(cfg.scene,name,AssetBaseCfg(prim_path='/World/Dynamic/'+name,
                    spawn=sim_utils.CuboidCfg(size=size,rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
                        collision_props=sim_utils.CollisionPropertiesCfg(),mass_props=sim_utils.MassPropertiesCfg(mass=1000.)),
                    init_state=AssetBaseCfg.InitialStateCfg(pos=pos)))
        initial_pose=initial_pose or [-2.,-2.,0.,0.]
        cfg.scene.robot.init_state.pos=(initial_pose[0],initial_pose[1],initial_pose[3]+.4)
        cfg.scene.robot.init_state.rot=tuple(yaw_quaternion(initial_pose[2]))
        cfg.sim.enable_scene_query_support=True
        cfg.scene.terrain.terrain_type='usd'; cfg.scene.terrain.usd_path=str(usd); cfg.scene.terrain.terrain_generator=None
        cfg.scene.terrain.max_init_terrain_level=None; cfg.curriculum.terrain_levels=None
        cfg.scene.height_scanner.mesh_prim_paths=[cfg.scene.terrain.prim_path+'/terrain/height_scan_mesh']
        # The public rough-terrain task casts from 20 m above open terrain.
        # Indoors that would sense the ceiling. Keep observation dimensions and
        # policy fixed, but cast from just above the body; record this adaptation.
        cfg.scene.height_scanner.offset.pos=(0.,0.,.05)
        cfg.scene.terrain.visual_material=None
        cfg.scene.sky_light.spawn.texture_file=None
        cfg.scene.env_spacing=20.; cfg.episode_length_s=100000.
        cfg.events.reset_base.params['pose_range']={}; cfg.events.reset_base.params['velocity_range']={}
        cfg.events.add_base_mass=None; cfg.events.physics_material=None
        cfg.terminations.base_contact=None; cfg.terminations.time_out=None
        cfg.commands.base_velocity.resampling_time_range=(1e9,1e9)
        cfg.commands.base_velocity.heading_command=False
        cfg.commands.base_velocity.rel_standing_envs=0.
        cfg.commands.base_velocity.rel_heading_envs=0.
        self.base_env=gym.make(task,cfg=cfg)
        agent_cfg=load_cfg_from_registry(task,'rsl_rl_cfg_entry_point')
        self.env=RslRlVecEnvWrapper(self.base_env,clip_actions=agent_cfg.clip_actions)
        self.runner=OnPolicyRunner(self.env,agent_cfg.to_dict(),log_dir=None,device=device)
        self.runner.load(str(checkpoint),load_optimizer=False,map_location=device)
        expected=torch.load(str(checkpoint),map_location=device,weights_only=False)['model_state_dict']
        actual=self.runner.alg.policy.state_dict()
        mismatched=[k for k,v in expected.items() if k not in actual or not torch.equal(v,actual[k])]
        self.policy_weight_audit={'checked_tensors':len(expected),'mismatched':mismatched}
        if mismatched: raise RuntimeError('Official policy weights did not load: '+str(mismatched))
        self.policy=self.runner.get_inference_policy(device=device)
        from .bundle import file_hash
        self.checkpoint_hash=file_hash(checkpoint)
        self.device=device; self.app=app; self.torch=torch
        self.raw=self.env.unwrapped; self.robot=self.raw.scene['robot']; self.stage=get_current_stage()
        self.low_dt=self.raw.step_dt; self.steps_per_nav=round(.1/self.low_dt)
        self.obs=self.env.get_observations(); self.profile=None
        self.foot_ids=[i for i,n in enumerate(self.robot.body_names) if n.endswith('_foot')]
        self.last_feet=None; self.foot_velocity=None; self.controller_debug=[]
        super().__init__('/World/envs/env_0/Robot',oracle)

    def reset(self,pose):
        # Isaac buffers created during policy inference remain inference tensors.
        # All subsequent reset mutations must use the same mode (including the
        # second episode); this does not change policy weights or reset frequency.
        with self.torch.inference_mode():
            return self._reset(pose)

    def _reset(self,pose):
        self.base_env.reset()
        state=self.robot.data.default_root_state.clone()
        state[0,:3]=self.torch.tensor([pose[0],pose[1],(pose[3] if len(pose)>3 else 0.)+.4],device=self.device)
        state[0,3:7]=self.torch.tensor(yaw_quaternion(pose[2]),device=self.device)
        state[0,7:]=0
        self.robot.write_root_state_to_sim(state); self.raw.scene.reset()
        self.reset_pose_writes+=1; self.margin_violation_steps=0; self.leg_odom=StanceOdometry()
        self.raw.command_manager.get_term('base_velocity').vel_command_b[:]=0.
        self.obs=self.env.get_observations()
        for _ in range(50): self._low_step(0.,0.)
        self.time=0.; self.truth_trajectory=[]; self.contact_events=[]; self.reset_contacts()
        if self.profile is None:
            position=self.robot.data.root_pos_w[0].cpu().numpy()
            masses=self.robot.root_physx_view.get_masses().cpu().numpy()
            body_poses={self.robot_prefix+'/'+name:(self.robot.data.body_pos_w[0,i].cpu().numpy(),self.robot.data.body_quat_w[0,i].cpu().numpy()) for i,name in enumerate(self.robot.body_names)}
            self.profile,self.profile_evidence=self.measure_profile(self.stage,GO2,'IsaacLab_2.3.1_RSL_RL_rough_official',position,masses.sum(),True,
                body_poses,(position,self.robot.data.root_quat_w[0].cpu().numpy()))
            inertias=self.robot.root_physx_view.get_inertias().cpu().numpy()
            self.profile.body_inertias={'body_names':self.robot.body_names,'simulator_inertias_kg_m2':inertias.tolist(),'body_masses_kg':masses.tolist()}
            self.profile.controller_hash=self.checkpoint_hash
            self.profile_evidence['adaptations']={'height_scanner_z_offset_m':.05,'original_height_scanner_z_offset_m':20.,
                'policy_observation_order_and_weights':'unchanged','environment_randomization':'disabled','privileged_low_level_state':True,
                'elevator_height_scan':'same 187-ray pattern and formula; live PhysX colliders while elevator active'}
            self.profile_evidence['policy_weight_audit']=self.policy_weight_audit
        return self.observe()

    def _low_step(self,linear,angular):
        with self.torch.inference_mode():
            return self._inference_step(linear,angular)

    def _inference_step(self,linear,angular):
        term=self.raw.command_manager.get_term('base_velocity')
        term.vel_command_b[0,:]=self.torch.tensor([linear,0.,angular],device=self.device)
        # Recompute observations after command override, retaining official order/scales.
        self.obs=self.env.get_observations()
        if self.elevator is not None:
            # The official Warp scanner is static-mesh only. During elevator
            # trials keep its 187-ray pattern/order/formula, but measure against
            # live physics colliders so the moving support is actually sensed.
            from isaaclab.utils.math import quat_apply_yaw
            sensor=self.raw.scene['height_scanner'];n=sensor.num_rays
            starts=quat_apply_yaw(self.robot.data.root_quat_w.repeat(1,n),sensor.ray_starts)+self.robot.data.root_pos_w.unsqueeze(1)
            starts=starts[0].cpu().numpy();heights=[]
            for origin in starts:
                hits=[];errors=[]
                def hit_callback(hit):
                    try:
                        distance=external_hit_distance(hit,self.robot_prefix)
                        if distance is not None:hits.append(distance)
                    except Exception as exc:errors.append(str(exc))
                    return True
                self.query.raycast_all(tuple(map(float,origin)),(0.,0.,-1.),30.,hit_callback)
                if errors:raise RuntimeError('Invalid live height sensor: '+errors[0])
                heights.append(float(origin[2])-(min(hits) if hits else 30.))
            height_obs=self.robot.data.root_pos_w[0,2]-self.torch.tensor(heights,device=self.device)-.5
            self.obs['policy'][0,48:]=height_obs.clamp(-1.,1.)
        with self.torch.inference_mode():
            actions=self.policy(self.obs)
            if len(self.controller_debug)<20 and (linear or angular):
                self.controller_debug.append({'requested':[linear,angular],
                    'first_observation':self.obs['policy'][0].cpu().tolist() if not self.controller_debug else None,
                    'observed_command':self.obs['policy'][0,9:12].cpu().tolist(),
                    'action_rms':float(actions.square().mean().sqrt()),
                    'height_min_max':[float(self.obs['policy'][0,48:].min()),float(self.obs['policy'][0,48:].max())],
                    'joint_pos':self.robot.data.joint_pos[0].cpu().tolist(),
                    'root_velocity_for_diagnostic_only':self.robot.data.root_lin_vel_b[0].cpu().tolist()})
            self.obs,_,dones,_=self.env.step(actions)
            if dones.any(): raise RuntimeError('Unexpected automatic robot reset; run invalidated')
        feet_w=self.robot.data.body_pos_w[0,self.foot_ids]
        from isaaclab.utils.math import quat_apply_inverse
        q=self.robot.data.root_quat_w[0].expand(len(self.foot_ids),4)
        feet_b=quat_apply_inverse(q,feet_w-self.robot.data.root_pos_w[0]).cpu().numpy()
        sensor=self.raw.scene['contact_forces']
        sensor_ids=[sensor.body_names.index(self.robot.body_names[i]) for i in self.foot_ids]
        force=sensor.data.net_forces_w[0,sensor_ids].norm(dim=-1).cpu().numpy()
        gyro=self.robot.data.root_ang_vel_b[0].cpu().numpy()
        self.foot_velocity=self.leg_odom.update(feet_b,force>5.,gyro,self.low_dt)
        nonfeet=[i for i,n in enumerate(sensor.body_names) if not n.endswith('_foot')]
        body_hit=bool((sensor.data.net_forces_w[0,nonfeet].norm(dim=-1)>10.).any().item())
        self.contacts['body_collision']|=body_hit
        self.contacts['fall']|=bool(self.robot.data.projected_gravity_b[0,2].item()>-.5)
        if body_hit: self.contact_events.append({'time':self.time,'body_collision':True,'source':'official_contact_forces'})

    def observe(self):
        position=self.robot.data.root_pos_w[0].cpu().numpy(); q=self.robot.data.root_quat_w[0].cpu().numpy(); yaw=yaw_from_quaternion(q)
        gyro=self.robot.data.root_ang_vel_b[0].cpu().numpy()
        sensor=self.raw.scene['contact_forces']
        forces=sensor.data.net_forces_w[0].norm(dim=-1).cpu().numpy()
        feet=[i for i,n in enumerate(sensor.body_names) if n.endswith('_foot')]
        nonfeet=[i for i,n in enumerate(sensor.body_names) if not n.endswith('_foot')]
        self.contacts['body_collision']|=bool((forces[nonfeet]>10.).any())
        self.contacts['fall']|=bool(self.robot.data.projected_gravity_b[0,2].item()>-.5)
        self.contacts['support_contacts']=int((forces[feet]>5.).sum())
        heights=position[2]+np.array([-.25,-.1,.05])
        scan=self.scan(position,yaw,heights)
        self.margin_violation_steps+=int(self.profile is not None and scan.min()<self.profile.radius+self.profile.margin)
        return Observation(self.time,None,float(gyro[2]),self.angles,scan,self.max_range,
            dict(self.contacts),np.array([position[0],position[1],yaw]) if self.oracle else None,self.foot_velocity)

    def step(self,linear,angular):
        self.reset_contacts()
        for _ in range(self.steps_per_nav):
            self.physics_events(self.low_dt,self.robot.data.root_pos_w[0].cpu().numpy())
            self._low_step(linear,angular); self.time+=self.low_dt
            position=self.robot.data.root_pos_w[0].cpu().numpy()
            self.truth_trajectory.append({'time':self.time,'xyz':position.tolist(),'command':[linear,angular]})
        if self.record_camera is not None:
            self.raw.sim.render(); self.capture_frame()
        return self.observe()

    def close(self): self.close_video(); self.subscription=None; self.base_env.close()
