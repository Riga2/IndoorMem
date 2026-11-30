"""World-cell memory retrieval with calibrated, per-frame 2-D occlusion.

Preserves MiniMax/IncreBoundary's balanced spatial union, floor/boundary mix,
view/pose factors and greedy selection. Vector intersections replace raster
ray marching. Boundary cells also require matching surface ID, side and door
state. There is no image-patch sampling or latent relevance mask in this module.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import cached_property
import math
import numpy as np
from numba import njit
from PIL import Image, ImageDraw
import indoormem.geometry.scene as house_geo


@dataclass(frozen=True)
class Settings:
    grid_size: int = 96
    grid_margin: float = .02
    ray_count: int = 257
    surface_dilation: int = 1
    near_depth: float = .02
    max_depth: float = 20.
    distance_scale: float = 4.
    minimum_distance_weight: float = .25
    query_anchors: int = 16
    floor_weight: float = .35
    pose_distance_scale: float = 4.
    view_angle_sigma_degrees: float = 45.
    minimum_pose_factor: float = .25
    minimum_view_angle_factor: float = .05
    surface_opposite_threshold_degrees: float = 100.
    surface_opposite_factor: float = .05
    k: int = 8
    selection_policy: str = "coverage-first"
    standalone_weight: float = 0.
    minimum_standalone_support: float = 1e-8
    min_marginal_gain: float = 1e-4
    min_support_improvement_gain: float = .001
    min_relative_gain: float = .01
    exclude_fixed_window: int = 8
    min_frame_gap: int = 8
    pose_position_tolerance: float = 1e-4
    pose_angle_tolerance_degrees: float = 1e-3

    def validate(self):
        for name in ('grid_size','ray_count','surface_dilation','query_anchors','k','exclude_fixed_window','min_frame_gap'):
            if type(getattr(self,name)) is not int:
                raise ValueError(f'{name} must be an integer')
        if not 8 <= self.grid_size <= 256 or self.ray_count < 3 or not 1 <= self.query_anchors <= 243 or not 0 <= self.k <= 8:
            raise ValueError('invalid grid/ray/anchor/memory counts')
        if min(self.surface_dilation,self.exclude_fixed_window,self.min_frame_gap) < 0 or self.surface_dilation > 4:
            raise ValueError('invalid dilation or frame gaps')
        if self.selection_policy not in ('coverage-first','weighted'):
            raise ValueError('selection_policy must be coverage-first or weighted')
        if self.selection_policy=='coverage-first' and self.standalone_weight!=0:
            raise ValueError('coverage-first requires standalone_weight=0; use weighted for the legacy bonus')
        if not all(math.isfinite(float(x)) for name,x in vars(self).items() if name!='selection_policy'):
            raise ValueError('all retrieval settings must be finite')
        if not 0 < self.grid_margin < .25 or not 0 < self.near_depth < self.max_depth:
            raise ValueError('invalid margin/depth range')
        if min(self.distance_scale,self.pose_distance_scale,self.view_angle_sigma_degrees) <= 0:
            raise ValueError('distance and angle scales must be positive')
        for name in ('floor_weight','minimum_distance_weight','minimum_pose_factor','minimum_view_angle_factor','surface_opposite_factor','min_relative_gain'):
            if not 0 <= getattr(self,name) <= 1: raise ValueError(f'invalid {name}')
        if not 0 <= self.surface_opposite_threshold_degrees <= 180 or min(self.standalone_weight,self.minimum_standalone_support,self.min_marginal_gain,self.min_support_improvement_gain)<0:
            raise ValueError('invalid gain/direction thresholds')
        if self.pose_position_tolerance<0 or not 0<=self.pose_angle_tolerance_degrees<=180:
            raise ValueError('invalid pose duplicate tolerances')


@dataclass
class Grid:
    size: int
    min_x: float
    min_z: float
    cell_size: float
    inside: np.ndarray

    @property
    def centers(self):
        row,col=np.indices((self.size,self.size))
        return np.column_stack((self.min_x+(col.ravel()+.5)*self.cell_size,
                                self.min_z+(row.ravel()+.5)*self.cell_size))

    def metadata(self):
        return dict(size=self.size,min_x=self.min_x,min_z=self.min_z,cell_size_meters=self.cell_size,
                    coordinates='row increases with world +Z; column increases with world +X',
                    floor_cell_count=int(self.inside.sum()))


def make_grid(scene, settings):
    polygons=[polygon for (_,kind),polys in scene.model.planes.items() if kind==house_geo.FLOOR for polygon in polys]
    if not polygons: raise ValueError('2-D retrieval requires room floor polygons')
    points=np.concatenate([np.asarray(p) for p in polygons])
    lo,hi=points.min(0),points.max(0)
    extent=float((hi-lo).max())/(1-2*settings.grid_margin)
    if extent<=0: raise ValueError('empty floorplan extent')
    low=(lo+hi-extent)/2
    grid=Grid(settings.grid_size,float(low[0]),float(low[1]),extent/settings.grid_size,np.zeros(settings.grid_size**2,bool))
    centers=grid.centers
    grid.inside=house_geo.points_inside_floorplan(centers[:,0],centers[:,1],polygons)
    return grid


@njit(cache=True)
def trace2d(origin, directions, rectangles, height, near, far):
    """Camera-Z parameter for unnormalized rays, stable rectangle IDs/sides."""
    depth=np.full(len(directions),far)
    ids=np.full(len(directions),-1,np.int32)
    sides=np.zeros(len(directions),np.int8)
    for i in range(len(directions)):
        dx,dz=directions[i]
        for j in range(len(rectangles)):
            ax,az,bx,bz,bottom,top=rectangles[j]
            if height<bottom-1e-8 or height>top+1e-8: continue
            ex,ez=bx-ax,bz-az
            denominator=dx*ez-dz*ex
            if abs(denominator)<1e-12: continue
            ox,oz=ax-origin[0],az-origin[1]
            t=(ox*ez-oz*ex)/denominator
            if t<near or t>far or t>=depth[i]-1e-9: continue
            u=(ox*dz-oz*dx)/denominator
            if u < -1e-8 or u > 1+1e-8: continue
            depth[i]=t;ids[i]=j
            side=ex*(origin[1]-az)-ez*(origin[0]-ax)
            sides[i]=1 if side>=0 else -1
    return depth,ids,sides


def dilate_surface(weight, ids, sides, radius):
    """Carry the identity of the winning hit along with max dilation."""
    out=weight.copy();out_id=ids.copy();out_side=sides.copy()
    height,width=weight.shape
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            y0,y1=max(0,dy),min(height,height+dy);x0,x1=max(0,dx),min(width,width+dx)
            source=weight[y0-dy:y1-dy,x0-dx:x1-dx]
            mask=source>out[y0:y1,x0:x1]
            out[y0:y1,x0:x1][mask]=source[mask]
            out_id[y0:y1,x0:x1][mask]=ids[y0-dy:y1-dy,x0-dx:x1-dx][mask]
            out_side[y0:y1,x0:x1][mask]=sides[y0-dy:y1-dy,x0-dx:x1-dx][mask]
    return out,out_id,out_side


def occupied_cells(rectangles,height,grid):
    # Conservative raster occupancy excludes cells touched by a wall/door from
    # the free-space channel. It never supplies visibility: vector rays do that.
    scale=4;image=Image.new('L',(grid.size*scale,grid.size*scale));draw=ImageDraw.Draw(image)
    for ax,az,bx,bz,bottom,top in rectangles:
        if bottom-1e-8<=height<=top+1e-8:
            draw.line(((ax-grid.min_x)/grid.cell_size*scale,(az-grid.min_z)/grid.cell_size*scale,
                       (bx-grid.min_x)/grid.cell_size*scale,(bz-grid.min_z)/grid.cell_size*scale),fill=255,width=1)
    return np.asarray(image).reshape(grid.size,scale,grid.size,scale).max(axis=(1,3)).ravel()>0


def visibility_maps(scene, frame, grid, settings, occupancy_cache=None):
    intr,rotation,origin3=scene.cameras[frame]
    if max(abs(rotation[1,0]),abs(rotation[1,2]),abs(rotation[0,1]),abs(rotation[2,1]))>1e-5:
        raise ValueError('2-D memory currently requires a level camera')
    origin=origin3[[0,2]];height=float(origin3[1]);rectangles=scene.frame_rectangles(frame)
    key=(tuple(scene.openness[frame]),height)
    if occupancy_cache is None: occupancy_cache={}
    if key not in occupancy_cache: occupancy_cache[key]=occupied_cells(rectangles,height,grid)
    occupied=occupancy_cache[key]
    centers=grid.centers;delta=centers-origin
    # Project cell centres into the horizontal camera plane, then cast one ray
    # per eligible world cell. No fan-polygon interpolation can leak through doors.
    camera_points=delta@rotation[np.ix_([0,2],[0,2])]
    z=camera_points[:,1]
    with np.errstate(divide='ignore',invalid='ignore'):
        camera_x=camera_points[:,0]/z
        u=camera_x*intr['fx']+intr['cx']
    eligible=grid.inside & ~occupied & (z>=settings.near_depth)&(z<=settings.max_depth)&(u>=-.5)&(u<intr['width']-.5)
    rows=np.flatnonzero(eligible)
    visible=np.zeros(len(centers),bool)
    if len(rows):
        depth,_,_=trace2d(origin,delta[rows]/z[rows,None],rectangles,height,settings.near_depth,settings.max_depth+1e-6)
        visible[rows]=depth>=z[rows]-1e-7
    distance=np.linalg.norm(delta,axis=1)
    half_fov=math.atan(intr['width']/(2*intr['fx']))
    angle=np.abs(np.arctan2(camera_points[:,0],z))
    angle_weight=np.exp(-.5*(angle/max(math.radians(5),.75*half_fov))**2)
    distance_weight=settings.minimum_distance_weight+(1-settings.minimum_distance_weight)*np.exp(-distance/settings.distance_scale)
    floor=np.rint(visible*angle_weight*distance_weight*255).astype(np.uint8)
    columns=np.linspace(0,intr['width']-1,settings.ray_count)
    camera_rays=np.column_stack(((columns-intr['cx'])/intr['fx'],np.zeros(len(columns)),np.ones(len(columns))))
    rays=(camera_rays@rotation.T)[:,[0,2]]
    depth,hit_id,hit_side=trace2d(origin,rays,rectangles,height,settings.near_depth,settings.max_depth)
    points=origin+rays*depth[:,None]
    cols=np.floor((points[:,0]-grid.min_x)/grid.cell_size).astype(int)
    rows=np.floor((points[:,1]-grid.min_z)/grid.cell_size).astype(int)
    center_offset=np.abs(columns-intr['cx'])/(intr['width']/2)
    weights=np.rint(255*np.exp(-.5*(center_offset/.72)**2)*(settings.minimum_distance_weight+(1-settings.minimum_distance_weight)*np.exp(-depth/settings.distance_scale))).astype(np.uint8)
    surface=np.zeros((grid.size,grid.size),np.uint8);ids=np.full(surface.shape,-1,np.int32);sides=np.zeros(surface.shape,np.int8)
    for i in range(len(rays)):
        row,col=rows[i],cols[i]
        if hit_id[i]>=0 and 0<=row<grid.size and 0<=col<grid.size and weights[i]>surface[row,col]:
            surface[row,col]=weights[i];ids[row,col]=hit_id[i];sides[row,col]=hit_side[i]
    surface,ids,sides=dilate_surface(surface,ids,sides,settings.surface_dilation)
    return floor,surface.ravel(),ids.ravel(),sides.ravel()


@dataclass
class Bank:
    scene: object
    grid: Grid
    floor: np.ndarray
    surface: np.ndarray
    surface_ids: np.ndarray
    surface_sides: np.ndarray

    @cached_property
    def cell_frame_index(self):
        """Sorted frame IDs per cell, built once from both visibility channels.

        Banks are snapshots: create a new Bank if its visibility maps change.
        The index is derived in memory, including when maps came from an NPZ.
        """
        return tuple(np.flatnonzero((self.floor[:,cell]>0)|(self.surface[:,cell]>0))
                     for cell in range(self.floor.shape[1]))


def build_bank(scene,settings):
    settings.validate();grid=make_grid(scene,settings)
    shape=(len(scene.frames),grid.size**2)
    floor=np.empty(shape,np.uint8);surface=np.empty(shape,np.uint8)
    ids=np.empty(shape,np.int32);sides=np.empty(shape,np.int8);cache={}
    for frame in range(len(scene.frames)):
        floor[frame],surface[frame],ids[frame],sides[frame]=visibility_maps(scene,frame,grid,settings,cache)
    return Bank(scene,grid,floor,surface,ids,sides)


def balanced_target(values):
    """Normalize each anchor; MAX over time on the SAME cell; normalize union."""
    values=values.astype(np.float32)/255
    normalized=values/np.maximum(values.sum(axis=1,keepdims=True),1e-8)
    best=np.argmax(normalized,axis=0)
    union=normalized.max(axis=0);total=float(union.sum())
    return union/max(total,1e-8),best,normalized,max(total,1e-8)


def pose_view_factors(centers,position,query_positions,anchor_indices,settings):
    distance=np.linalg.norm(query_positions-position,axis=1)
    pose=settings.minimum_pose_factor+(1-settings.minimum_pose_factor)*np.exp(-distance/settings.pose_distance_scale)
    old=centers-position;new=centers-query_positions[anchor_indices]
    denominator=np.linalg.norm(old,axis=1)*np.linalg.norm(new,axis=1)
    cosine=np.ones(len(centers),np.float32)
    valid=denominator>1e-8
    cosine[valid]=np.sum(old[valid]*new[valid],axis=1)/denominator[valid]
    angle=np.degrees(np.arccos(np.clip(cosine,-1,1)))
    direction=settings.minimum_view_angle_factor+(1-settings.minimum_view_angle_factor)*np.exp(-.5*(angle/settings.view_angle_sigma_degrees)**2)
    base=pose[anchor_indices]*direction
    return np.sqrt(base),np.sqrt(base*np.where(angle>=settings.surface_opposite_threshold_degrees,settings.surface_opposite_factor,1.))


def validate_query(target,candidates):
    if not target or candidates!=sorted(set(candidates)) or any(i<0 or i>=target[0] for i in candidates):
        raise ValueError('memory candidates must be unique, sorted and strictly historical')


def query_anchors(target,settings):
    anchor_indices=np.unique(np.rint(np.linspace(0,len(target)-1,settings.query_anchors)).astype(int))
    return np.asarray(target)[anchor_indices]


def cell_index_candidates(bank,target,candidates,settings):
    """Drop only frames with provably zero support on the query's cells.

    Using the same anchors as support_maps preserves its exact query domain.
    A frame absent from every queried cell has zero floor AND boundary support,
    so greedy cannot select it. Surface ID/side/door and pose checks still run
    in support_maps/greedy on all remaining candidates; this is not sampling.
    """
    validate_query(target,candidates)
    if not candidates:
        return []
    anchors=query_anchors(target,settings)
    active=np.flatnonzero(np.any(bank.floor[anchors]>0,axis=0)|np.any(bank.surface[anchors]>0,axis=0))
    if not len(active):
        return []
    # Posting lists include the complete precomputed trajectory. Slice each
    # sorted list before P1 to avoid including current/future observations.
    matching=np.zeros(target[0],bool)
    index=bank.cell_frame_index
    for cell in active:
        frames=index[cell]
        matching[frames[:np.searchsorted(frames,target[0])]]=True
    candidates_array=np.asarray(candidates)
    # Preserve the caller's subset and stable frame order, including score ties.
    return candidates_array[matching[candidates_array]].tolist()


def support_maps(bank,target,candidates,settings):
    validate_query(target,candidates)
    anchors=query_anchors(target,settings)
    ft,fb,_,_=balanced_target(bank.floor[anchors]);st,sb,snorm,stotal=balanced_target(bank.surface[anchors])
    active=np.flatnonzero((ft>0)|(st>0))
    ft,st=ft[active],st[active];combined=np.where(st>=ft,sb[active],fb[active])
    snorm=snorm[:,active]
    centers=bank.grid.centers[active].astype(np.float32)
    positions=np.asarray([bank.scene.cameras[int(i)][2][[0,2]] for i in anchors],np.float32)
    query_ids=bank.surface_ids[anchors][:,active];query_sides=bank.surface_sides[anchors][:,active]
    # Stable physical IDs prevent a moving leaf and a wall that occupy the same
    # cell at different times from matching. For doors, openness must also match.
    surface_door=bank.scene.surface_door
    query_doors=np.where(query_ids>=0,surface_door[np.maximum(query_ids,0)],-1)
    frames=[*candidates,target[0]]
    floor_support=np.zeros((len(frames),len(active)),np.float32);boundary_support=np.zeros_like(floor_support)
    retained=[]
    for row,frame in enumerate(frames):
        position=bank.scene.cameras[frame][2][[0,2]].astype(np.float32)
        ff,_=pose_view_factors(centers,position,positions,combined,settings)
        floor_support[row]=settings.floor_weight*(bank.floor[frame,active].astype(np.float32)/255)*ft*ff
        mid=bank.surface_ids[frame,active];side=bank.surface_sides[frame,active]
        compatible=np.zeros(len(active),np.float32);best=np.zeros(len(active),np.int64)
        for a,anchor in enumerate(anchors):
            valid=(mid>=0)&(mid==query_ids[a])&(side==query_sides[a])
            moving=query_doors[a]>=0
            if moving.any():
                ds=query_doors[a,moving]
                valid[moving]&=np.abs(bank.scene.openness[frame,ds]-bank.scene.openness[anchor,ds])<=1e-6
            update=valid&(snorm[a]>compatible)
            compatible[update]=snorm[a,update];best[update]=a
        _,sf=pose_view_factors(centers,position,positions,best,settings)
        boundary_support[row]=(1-settings.floor_weight)*(bank.surface[frame,active].astype(np.float32)/255)*(compatible/stotal)*sf
        raw=bank.surface[frame,active].sum(dtype=np.float64)
        retained.append(float(bank.surface[frame,active][compatible>0].sum(dtype=np.float64)/raw) if raw else 1.)
    return dict(anchors=anchors.tolist(),cells=active,centers=centers,target_floor=ft,target_boundary=st,
                floor=floor_support,boundary=boundary_support,total=floor_support+boundary_support,
                surface_retained_ratios=retained,
                camera_positions=np.asarray([bank.scene.cameras[f][2] for f in frames],np.float64),
                camera_rotations=np.asarray([bank.scene.cameras[f][1] for f in frames],np.float64))


def same_pose_mask(positions,rotations,reference,settings):
    """Match optical 3-D position AND orientation, independent of door state.

    For rotation matrices, ||R1-R2||_F = 2*sqrt(2)*sin(angle/2).
    Comparing matrix differences handles 0/360-degree wrap and yields zero
    for an identical saved matrix even with slight orthogonality roundoff.
    """
    distance=np.linalg.norm(positions-positions[reference],axis=1)
    difference=np.linalg.norm(rotations-rotations[reference],axis=(1,2))
    rotation_limit=2*math.sqrt(2)*math.sin(math.radians(settings.pose_angle_tolerance_degrees)/2)
    return (distance<=settings.pose_position_tolerance)&(difference<=rotation_limit)


def greedy(support,candidates,first_frame,settings,*,capture=False):
    """Prefer support on unseen world cells before upgrading covered cells.

    A world cell is already covered when the MAX mixed support from P1 and
    selected memories is positive. New support and upgrades partition the
    usual marginal gain exactly; the geometric gates and channel mix are
    applied by support_maps before this ranking step.
    """
    total=support['total'];covered=total[-1].copy();standalone=total[:-1].sum(axis=1)
    count=len(candidates)
    positions=np.asarray(support['camera_positions'],np.float64)
    rotations=np.asarray(support['camera_rotations'],np.float64)
    if positions.shape!=(count+1,3) or rotations.shape!=(count+1,3,3) or not np.isfinite(positions).all() or not np.isfinite(rotations).all():
        raise ValueError('invalid camera poses for memory deduplication')
    duplicate_reference=np.full(count,-1,np.int32)
    duplicate_reference[same_pose_mask(positions,rotations,count,settings)[:-1]]=first_frame
    first_gain=None;first_new_gain=None;selected=[];details=[];decisions=[]
    initial=float(covered.sum());stop='maximum_memories'
    for step in range(settings.k+1):
        delta=np.maximum(total[:-1]-covered,0)
        marginal=delta.sum(axis=1)
        unseen=covered==0
        new_gain=delta[:,unseen].sum(axis=1)
        improvement=delta[:,~unseen].sum(axis=1)
        new_count=np.count_nonzero(delta[:,unseen]>0,axis=1).astype(np.int32)
        improved_count=np.count_nonzero(delta[:,~unseen]>0,axis=1).astype(np.int32)
        threshold=max(settings.min_marginal_gain,(first_gain or 0)*settings.min_relative_gain)
        new_threshold=max(settings.min_marginal_gain,(first_new_gain or 0)*settings.min_relative_gain)
        # reason: 0 eligible, 1 selected, 2 selected-frame gap, 3 low gain,
        # 4 too close to P1, 5 no standalone support, 6 defer until new coverage,
        # 7 covered-cell improvement below its independent absolute minimum,
        # 8 same optical pose as P1 or a previously selected memory.
        reasons=np.zeros(len(candidates),np.uint8)
        reasons[standalone<=settings.minimum_standalone_support]=5
        reasons[duplicate_reference>=0]=8
        if settings.exclude_fixed_window:
            reasons[np.abs(np.asarray(candidates)-first_frame)<=settings.exclude_fixed_window]=4
        for f in selected:
            reasons[np.abs(np.asarray(candidates)-f)<settings.min_frame_gap]=2
        for f in selected:reasons[candidates.index(f)]=1
        available=reasons==0
        secondary=np.zeros(len(candidates),np.float32)
        if settings.selection_policy=='coverage-first' and np.any(available&(new_gain>new_threshold)):
            phase='new_coverage';scores=new_gain;secondary=improvement
            reasons[available&(new_gain<=new_threshold)]=6
        else:
            phase='support_improvement' if settings.selection_policy=='coverage-first' else 'weighted'
            scores=marginal if settings.selection_policy=='coverage-first' else marginal+settings.standalone_weight*standalone
            reasons[available&(marginal<=threshold)]=3
            if phase=='support_improvement':
                # This gate applies to upgrades alone. A residual, subthreshold
                # new region must not let a weak upgrade reach the cutoff.
                # Compare in the stored float32 score domain; equality passes.
                reasons[(reasons==0)&(improvement<np.float32(settings.min_support_improvement_gain))]=7
        if capture:
            decisions.append(dict(threshold=threshold,new_coverage_threshold=new_threshold,phase=phase,
                min_support_improvement_gain=settings.min_support_improvement_gain,
                pose_duplicate_reference=duplicate_reference.copy(),
                marginal=marginal.copy(),scores=scores.copy(),secondary_scores=secondary.copy(),reasons=reasons,
                new_coverage_gain=new_gain.copy(),support_improvement_gain=improvement.copy(),
                new_cell_count=new_count.copy(),improved_cell_count=improved_count.copy()))
        if step==settings.k:break
        eligible=np.flatnonzero(reasons==0)
        if not len(eligible):stop='no_eligible_additional_coverage';break
        # Lexicographic order: primary gain, then upgrades on an exact primary
        # tie, then stable frame index. An upgrade cannot outweigh new coverage.
        order=np.lexsort((np.asarray(candidates)[eligible],-secondary[eligible],-scores[eligible]))
        best=int(eligible[order[0]])
        gain=float(marginal[best]);first_gain=gain if first_gain is None else first_gain
        if phase=='new_coverage' and first_new_gain is None:first_new_gain=float(new_gain[best])
        covered=np.maximum(covered,total[best]);selected.append(candidates[best])
        matches=same_pose_mask(positions,rotations,best,settings)[:-1]
        duplicate_reference[matches&(duplicate_reference<0)]=candidates[best]
        details.append(dict(frame_index=candidates[best],marginal_gain=gain,selection_score=float(scores[best]),
            selection_phase=phase,new_coverage_gain=float(new_gain[best]),support_improvement_gain=float(improvement[best]),
            new_cell_count=int(new_count[best]),improved_cell_count=int(improved_count[best]),
            standalone_support=float(standalone[best]),coverage_after=float(covered.sum()),
            standalone_floor_support=float(support['floor'][best].sum()),
            standalone_boundary_support=float(support['boundary'][best].sum()),
            surface_same_side_state_retained_ratio=support['surface_retained_ratios'][best]))
    diagnostics=dict(query_anchor_indices=support['anchors'],fixed_first_frame_index=first_frame,
        pose_deduplication=dict(position_tolerance_meters=settings.pose_position_tolerance,angle_tolerance_degrees=settings.pose_angle_tolerance_degrees),
        selection_policy=settings.selection_policy,min_support_improvement_gain=settings.min_support_improvement_gain,initial_coverage=initial,final_coverage=float(covered.sum()),stop_reason=stop,selected=details,
        target_cell_count=len(support['cells']),target_floor_cell_count=int((support['target_floor']>0).sum()),
        target_boundary_cell_count=int((support['target_boundary']>0).sum()))
    return selected,diagnostics,decisions


def retrieve(bank,target,candidates,settings):
    candidates=cell_index_candidates(bank,target,candidates,settings)
    support=support_maps(bank,target,candidates,settings)
    selected,diagnostics,_=greedy(support,candidates,target[0],settings)
    return selected,diagnostics
