import pybullet as p
import pybullet_utils.bullet_client as bc
import pybullet_data

# from mpinets.types import PlanningProblem, ProblemSet
# from geometrout.primitive import Cuboid, Cylinder
from robofin.robots import FrankaRobot

import numpy as np
import time
import re
import os
import h5py

class RobotEnvironment:

    def __init__(self, gui = True, timestep = 1/480, manipulator = True, benchmarking = False):

        self.client_id = bc.BulletClient(p.GUI if gui else p.DIRECT)            # Initialize the bullet client
        self.client_id.setAdditionalSearchPath(pybullet_data.getDataPath())     # Add pybullet's data package to path
        self.client_id.setTimeStep(timestep)                                    # Set simulation timestep
        self.client_id.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 0)        # Disable Shadows

        self.timestep = timestep
        self.benchmarking = benchmarking
        
        p.setAdditionalSearchPath(pybullet_data.getDataPath())      # Add pybullet's data package to path   

        self.colors = {'blue': np.array([78, 121, 167]) / 255.0,  # blue
                       'green': np.array([89, 161, 79]) / 255.0,  # green
                       'brown': np.array([156, 117, 95]) / 255.0,  # brown
                       'orange': np.array([242, 142, 43]) / 255.0,  # orange
                       'yellow': np.array([237, 201, 72]) / 255.0,  # yellow
                       'gray': np.array([186, 176, 172]) / 255.0,  # gray
                       'red': np.array([255, 87, 89]) / 255.0,  # red
                       'purple': np.array([176, 122, 161]) / 255.0,  # purple
                       'cyan': np.array([118, 183, 178]) / 255.0,  # cyan
                       'pink': np.array([255, 157, 167]) / 255.0}  # pink
        
        target = self.client_id.getDebugVisualizerCamera()[11]          # Get cartesian coordinates of the camera's focus
        self.client_id.resetDebugVisualizerCamera(                      # Reset initial camera position
            cameraDistance=1.5,
            cameraYaw=90,
            cameraPitch=-25,
            cameraTargetPosition=target,
        )
        
        p.resetSimulation()                             
        self.client_id.setGravity(0, 0, -9.8)           # Set Gravity

        # self.plane = self.client_id.loadURDF("plane.urdf", basePosition=(0, 0, 0), useFixedBase=True)   # Load a floor
        
        # self.client_id.changeDynamics(                  # Set physical properties of the floor
        #     self.plane,
        #     -1,
        #     lateralFriction=1.1,
        #     restitution=0.5,
        #     linearDamping=0.5,
        #     angularDamping=0.5,
        # )

        if manipulator:
            self.initialize_manipulator()

        self.obs_ids = []

    def initialize_manipulator(self, urdf_file = "franka_panda/panda.urdf", base_position = (0, 0, 0)):

        self.manipulator = self.client_id.loadURDF(urdf_file, basePosition = base_position, useFixedBase = True)
        self.joints = []

        for i in range(self.client_id.getNumJoints(self.manipulator)):

            info = self.client_id.getJointInfo(self.manipulator, i)

            joint_id = info[0]
            joint_name = info[1].decode("utf-8")
            joint_type = info[2]

            if joint_name == "panda_grasptarget_hand":
                self.end_effector = joint_id

            if joint_type == self.client_id.JOINT_REVOLUTE:
                self.joints.append(joint_id)

        self.joint_lower_limits = np.array([-166*(np.pi/180), 
                                           -101*(np.pi/180), 
                                           -166*(np.pi/180), 
                                           -176*(np.pi/180),
                                           -166*(np.pi/180),
                                           -1*(np.pi/180),
                                           -166*(np.pi/180)])
        
        self.joint_upper_limits = np.array([166*(np.pi/180), 
                                           101*(np.pi/180), 
                                           166*(np.pi/180), 
                                           -4*(np.pi/180),
                                           166*(np.pi/180),
                                           215*(np.pi/180),
                                           166*(np.pi/180)])
        
        links_folder_path = f'{pybullet_data.getDataPath()}/franka_panda/meshes/collision/'
        try:
            link_file_names = os.listdir(links_folder_path)
        except OSError as e:
            print(f"Error reading files in folder: {e}")
       
        self.link_meshes = {}
        self.link_dimensions = {}
        self.link_centers = {}

        self.link_index_to_name = ['link0', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7',
                                   'hand', 'finger', 'finger', 'finger', 'finger']

        for file_name in link_file_names:

            if file_name[-4:] == ".obj":
                vertices = []    
                link_name = file_name[:-4]
                with open(links_folder_path + file_name, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith('v '):
                            vertex = re.split(r'\s+', line)[1:4]
                            vertex = np.array([float(coord) for coord in vertex])
                            vertices.append(vertex)
                self.link_meshes[link_name] = np.array(vertices)
                max_point = np.max(self.link_meshes[link_name], axis = 0)
                min_point = np.min(self.link_meshes[link_name], axis = 0)
                self.link_dimensions[link_name] = max_point - min_point
                self.link_centers[link_name] = self.link_dimensions[link_name]/2 + min_point
    
    def get_mpinet_scene(self, index, data = 'train'):

        d_path = '/home/vishal/Volume_E/Active/Undergrad_research/CoRL2023/datasets/nvidia_MPI/mpinets_hybrid_training_data/val/'
        # with h5py.File("mpinet_dataset/" + data + ".hdf5", "r") as f:
        with h5py.File(d_path + data + ".hdf5", "r") as f:

            cuboid_centers = f['cuboid_centers'][index]
            cuboid_dims = f['cuboid_dims'][index]
            cuboid_quaternions = np.roll(f['cuboid_quaternions'][index], -1, axis = 1)

            cylinder_centers = f['cylinder_centers'][index]
            cylinder_heights = f['cylinder_heights'][index]
            cylinder_quaternions = np.roll(f['cylinder_quaternions'][index], -1, axis = 1)
            cylinder_radii = f['cylinder_radii'][index]

            num_cuboids = np.argmax(np.any(cuboid_dims == 0, axis = 1))
            num_cylinders = np.argmax(np.any(cylinder_heights == 0, axis = 1))

            cuboid_centers = cuboid_centers[:num_cuboids]
            cuboid_dims = cuboid_dims[:num_cuboids]
            cuboid_quaternions = cuboid_quaternions[:num_cuboids]

            cuboid_config = np.concatenate([cuboid_centers, cuboid_quaternions, cuboid_dims], axis = 1)
            
            cylinder_centers = cylinder_centers[:num_cylinders]
            cylinder_heights = cylinder_heights[:num_cylinders]
            cylinder_quaternions = cylinder_quaternions[:num_cylinders]
            cylinder_radii = cylinder_radii[:num_cylinders]

            cylinder_config = np.concatenate([cylinder_centers, cylinder_quaternions, cylinder_radii, cylinder_heights], axis = 1)

            cylinder_cuboid_dims = np.zeros((num_cylinders, 3))
            cylinder_cuboid_dims[:, 0] = cylinder_radii[:, 0]
            cylinder_cuboid_dims[:, 1] = cylinder_radii[:, 0]
            cylinder_cuboid_dims[:, 2] = cylinder_heights[:, 0]

            obstacle_centers = np.concatenate([cuboid_centers, cylinder_centers], axis = 0)
            obstacle_dims = np.concatenate([cuboid_dims, cylinder_cuboid_dims], axis = 0)
            obstacle_quaternions = np.concatenate([cuboid_quaternions, cylinder_quaternions], axis = 0)

            obstacle_config = np.concatenate([obstacle_centers, obstacle_quaternions, obstacle_dims], axis = 1)

            start = f['hybrid_solutions'][index][0, :]
            goal = f['hybrid_solutions'][index][-1, :]

            print(f"Actual Start: {start}")
            print(f"Actual Goal: {goal}")

            goal_ee = FrankaRobot.fk(goal, eff_frame="right_gripper")

            # goal_ee = data.target # SE3 Pose

            joint_7_samples = np.concatenate((np.random.uniform(-2.8973, 2.8973, 50), np.linspace(-2.8973, 2.8973, 50)))
            all_ik_goals = []
            for ik_sol_num, joint_ang in enumerate(joint_7_samples):
                ik_solutions = np.array(FrankaRobot.ik(goal_ee, joint_ang, 'right_gripper')).reshape((-1, 7))
                if len(ik_solutions)==0:
                    continue

                if len(all_ik_goals)==0:
                    all_ik_goals = ik_solutions.reshape((-1, 7))
                else:
                    all_ik_goals = np.vstack((all_ik_goals, ik_solutions[0].reshape((-1, 7)))) # n*7
                
            print(f"Total IK Solutions: {len(all_ik_goals)}")

            return obstacle_config, cuboid_config, cylinder_config, start, all_ik_goals # goal
    
    def spawn_cuboids(self, cuboid_config):

        for i in range(cuboid_config.shape[0]):
            
            vuid = self.client_id.createVisualShape(p.GEOM_BOX, 
                                        halfExtents = cuboid_config[i, 7:]/2,
                                        rgbaColor = np.hstack([self.colors['yellow'], np.array([1.0])]))

            obs_id = self.client_id.createMultiBody(baseVisualShapeIndex = vuid, 
                                                basePosition = cuboid_config[i, :3], 
                                                baseOrientation = cuboid_config[i, 3:7])
            
            self.obs_ids.append(obs_id)

    def spawn_cylinders(self, cylinder_config):

        for i in range(cylinder_config.shape[0]):
            
            vuid = self.client_id.createVisualShape(p.GEOM_CYLINDER, 
                                        radius = cylinder_config[i, 7],
                                        length = cylinder_config[i, 8],
                                        rgbaColor = np.hstack([self.colors['yellow'], np.array([1.0])]))

            obs_id = self.client_id.createMultiBody(baseVisualShapeIndex = vuid, 
                                                basePosition = cylinder_config[i, :3], 
                                                baseOrientation = cylinder_config[i, 3:7])
            
            self.obs_ids.append(obs_id)
    
    def spawn_collision_cuboids(self, cuboid_config):

        for i in range(cuboid_config.shape[0]):
            
            cuid = self.client_id.createCollisionShape(p.GEOM_BOX, 
                                                       halfExtents = cuboid_config[i, 7:]/2)
            
            vuid = self.client_id.createVisualShape(p.GEOM_BOX, 
                                                    halfExtents = cuboid_config[i, 7:]/2,
                                                    rgbaColor = np.hstack([self.colors['yellow'], np.array([1.0])]))

            obs_id = self.client_id.createMultiBody(baseMass = 0.,
                                                    baseCollisionShapeIndex = cuid,
                                                    baseVisualShapeIndex = vuid, 
                                                    basePosition = cuboid_config[i, :3], 
                                                    baseOrientation = cuboid_config[i, 3:7])
            
            self.obs_ids.append(obs_id)

    def spawn_collision_cylinders(self, cylinder_config):

        for i in range(cylinder_config.shape[0]):
            
            cuid = self.client_id.createCollisionShape(p.GEOM_CYLINDER, 
                                                       radius = cylinder_config[i, 7],
                                                       height = cylinder_config[i, 8])                                                   
            
            vuid = self.client_id.createVisualShape(p.GEOM_CYLINDER, 
                                                    radius = cylinder_config[i, 7],
                                                    length = cylinder_config[i, 8],
                                                    rgbaColor = np.hstack([self.colors['yellow'], np.array([1.0])]))

            obs_id = self.client_id.createMultiBody(baseMass = 0.,
                                                    baseCollisionShapeIndex = cuid, 
                                                    baseVisualShapeIndex = vuid, 
                                                    basePosition = cylinder_config[i, :3], 
                                                    baseOrientation = cylinder_config[i, 3:7])
            
            self.obs_ids.append(obs_id)
    
    def clear_obstacles(self):

        for id in self.obs_ids:
            self.client_id.removeBody(id)
        self.obs_ids = []
    
    def clip_joints(self, joints):

        return np.clip(joints, self.joint_lower_limits[np.newaxis, :, np.newaxis], self.joint_upper_limits[np.newaxis, :, np.newaxis])
    
    def draw_link_bounding_boxes(self):

        self.link_poses = []
        self.link_bounding_vertices = []
        
        self.link_bounding_objs = []

        for link_index in range(0, 11):     # The 12th link (i.e. 11th index) is the grasp target and is not needed   
                
            if link_index not in [8, 9]:    

                link_name = self.link_index_to_name[link_index+1]

                l, b, h = self.link_dimensions[link_name][0], self.link_dimensions[link_name][1], self.link_dimensions[link_name][2]

                if link_index == 7:
                    frame_pos, _ = self.client_id.getLinkState(self.manipulator, 7)[4:6]
                    _, frame_ori = self.client_id.getLinkState(self.manipulator, 10)[4:6]
                elif link_index != -1:
                    frame_pos, frame_ori = self.client_id.getLinkState(self.manipulator, link_index)[4:6]
                else:
                    frame_pos, frame_ori = self.client_id.getBasePositionAndOrientation(self.manipulator)
                world_transform = self.pose_to_transformation(np.array([*frame_pos, *frame_ori]))

                link_dimensions = self.link_dimensions[link_name].copy()
                if link_index == 10:
                    link_dimensions[1] *= 4

                world_link_center = (world_transform @ np.vstack((np.expand_dims(self.link_centers[link_name], 1), 1)))[:-1, 0]

            vertices = np.array([[-l/2, -b/2, -h/2],
                                [ l/2, -b/2, -h/2],
                                [ l/2,  b/2, -h/2],
                                [-l/2,  b/2, -h/2],
                                [-l/2, -b/2,  h/2],
                                [ l/2, -b/2,  h/2],
                                [ l/2,  b/2,  h/2],
                                [-l/2,  b/2,  h/2]])
            vertices = vertices + np.array([self.link_centers[link_name]])
            vertices = world_transform @ np.vstack((vertices.T, np.ones(8)))
            self.link_bounding_vertices.append(vertices.T[:, :-1])

            self.link_poses.append(np.array([*world_link_center, *frame_ori]))
            
            vuid = self.client_id.createVisualShape(p.GEOM_BOX, 
                                    halfExtents = link_dimensions/2,
                                    rgbaColor = np.hstack([self.colors['red'], np.array([1.0])]))
            
            obj_id = self.client_id.createMultiBody(baseVisualShapeIndex = vuid, 
                                                    basePosition = world_link_center, 
                                                    baseOrientation = frame_ori)
            
            self.link_bounding_objs.append(obj_id)
    
    def clear_bounding_boxes(self):

        for obj_id in self.link_bounding_objs:
            self.client_id.removeBody(obj_id)
    
    def get_joint_positions(self):

        return np.array([self.client_id.getJointState(self.manipulator, i)[0] for i in self.joints])
    
    def get_joint_velocities(self):

        return np.array([self.client_id.getJointState(self.manipulator, i)[1] for i in self.joints])

    def get_tf_mat(self, i, joint_angles):
        
        dh_params = np.array([[0, 0.333, 0, joint_angles[0]],
                    [0, 0, -np.pi / 2, joint_angles[1]],
                    [0, 0.316, np.pi / 2, joint_angles[2]],
                    [0.0825, 0, np.pi / 2, joint_angles[3]],
                    [-0.0825, 0.384, -np.pi / 2, joint_angles[4]],
                    [0, 0, np.pi / 2, joint_angles[5]],
                    [0.088, 0, np.pi / 2, joint_angles[6]],
                    [0, 0.107, 0, 0],
                    [0, 0, 0, -np.pi / 4],
                    [0.0, 0.1034, 0, 0]], dtype=np.float64)
        
        a = dh_params[i][0]
        d = dh_params[i][1]
        alpha = dh_params[i][2]
        theta = dh_params[i][3]
        q = theta

        return np.array([[np.cos(q), -np.sin(q), 0, a],
                        [np.sin(q) * np.cos(alpha), np.cos(q) * np.cos(alpha), -np.sin(alpha), -np.sin(alpha) * d],
                        [np.sin(q) * np.sin(alpha), np.cos(q) * np.sin(alpha), np.cos(alpha), np.cos(alpha) * d],
                        [0, 0, 0, 1]])

    def draw_frame(self, transform, scale_factor = 0.2):

        unit_axes_world = np.array([[scale_factor, 0, 0], 
                                    [0, scale_factor, 0], 
                                    [0, 0, scale_factor],
                                    [1, 1, 1]])
        axis_points = ((transform @ unit_axes_world)[:3, :]).T
        axis_center = transform[:3, 3]

        l1 = self.client_id.addUserDebugLine(axis_center, axis_points[0], self.colors['red'], lineWidth = 4)
        l2 = self.client_id.addUserDebugLine(axis_center, axis_points[1], self.colors['green'], lineWidth = 4)
        l3 = self.client_id.addUserDebugLine(axis_center, axis_points[2], self.colors['blue'], lineWidth = 4)

        frame_id = [l1, l2, l3]

        return frame_id[:]
    
    def remove_frame(self, frame_id):

        for id in frame_id:
            self.client_id.removeUserDebugItem(id)
        
    def inverse_of_transform(self, matrix):

        # Extract the rotation part and translation part of the matrix
        rotation_part = matrix[:3, :3]
        translation_part = matrix[:3, 3]
        
        # Calculate the inverse of the rotation part
        inverse_rotation = np.linalg.inv(rotation_part)
        
        # Calculate the new translation by applying the inverse rotation
        inverse_translation = -inverse_rotation.dot(translation_part)
        
        # Create the inverse transformation matrix
        inverse_matrix = np.zeros_like(matrix)
        inverse_matrix[:3, :3] = inverse_rotation
        inverse_matrix[:3, 3] = inverse_translation
        inverse_matrix[3, 3] = 1.0
        
        return inverse_matrix.copy()
    
    def forward_kinematics(self, joint_angles):

        T_EE = np.identity(4)
        for i in range(7 + 3):
            T_EE = T_EE @ self.get_tf_mat(i, joint_angles)

        return T_EE
    
    def get_jacobian(self, joint_angles):

        T_EE = self.get_ee_tf_mat(joint_angles)

        J = np.zeros((6, 10))
        T = np.identity(4)
        for i in range(7 + 3):
            T = T @ self.get_tf_mat(i, joint_angles)

            p = T_EE[:3, 3] - T[:3, 3]
            z = T[:3, 2]

            J[:3, i] = np.cross(z, p)
            J[3:, i] = z

        return J[:, :7]
    
    def inverse_kinematics(self, point, euler_orientation = None):

        if type(euler_orientation) == type(None):
            point = self.client_id.calculateInverseKinematics(self.manipulator, self.end_effector, point)
        else:
            quat = self.client_id.getQuaternionFromEuler(euler_orientation)
            point = self.client_id.calculateInverseKinematics(self.manipulator, self.end_effector, point, quat)

        return point
    
    def get_end_effector_pose(self):

        pos, ori = self.client_id.getLinkState(self.manipulator, 11, computeForwardKinematics = 1)[:2]
        pose = np.array([*pos, *ori])

        return pose
    
    def get_end_effector_transformation(self):

        pose = self.get_end_effector_pose()        
        transform = self.pose_to_transformation(pose)

        return transform

    def pose_to_transformation(self, pose):

        pos = pose[:3]
        quat = pose[3:]

        rotation_matrix = self.quaternion_to_rotation_matrix(quat)

        transform = np.zeros((4, 4))
        transform[:3, :3] = rotation_matrix.copy()
        transform[:3, 3] = pos.copy()
        transform[3, 3] = 1

        return transform

    def euler_to_rotation_matrix(yaw, pitch, roll):
        
        Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                    [np.sin(yaw), np.cos(yaw), 0],
                    [0, 0, 1]])

        Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)],
                    [0, 1, 0],
                    [-np.sin(pitch), 0, np.cos(pitch)]])

        Rx = np.array([[1, 0, 0],
                    [0, np.cos(roll), -np.sin(roll)],
                    [0, np.sin(roll), np.cos(roll)]])

        R = Rz @ (Ry @ Rx)
        
        return R
    
    def quaternion_to_rotation_matrix(self, quat):
        """
        Convert a quaternion to a rotation matrix.
        
        :param q: Quaternion [w, x, y, z]
        :return: 3x3 rotation matrix
        """
        # w, x, y, z = quat
        # rotation_matrix = np.array([[1 - 2*y**2 - 2*z**2,  2*x*y - 2*z*w,        2*x*z + 2*y*w],
        #                             [2*x*y + 2*z*w,        1 - 2*x**2 - 2*z**2,  2*y*z - 2*x*w],
        #                             [2*x*z - 2*y*w,        2*y*z + 2*x*w,        1 - 2*x**2 - 2*y**2]])
        
        mat = np.array(self.client_id.getMatrixFromQuaternion(quat))
        rotation_matrix = np.reshape(mat, (3, 3))

        return rotation_matrix
        
    def rotation_matrix_to_quaternion(self, R):
        
        trace = np.trace(R)

        if trace > 0:
            S = np.sqrt(trace + 1.0) * 2
            qw = 0.25 * S
            qx = (R[2, 1] - R[1, 2]) / S
            qy = (R[0, 2] - R[2, 0]) / S
            qz = (R[1, 0] - R[0, 1]) / S
        elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
            S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            qw = (R[2, 1] - R[1, 2]) / S
            qx = 0.25 * S
            qy = (R[0, 1] + R[1, 0]) / S
            qz = (R[0, 2] + R[2, 0]) / S
        elif R[1, 1] > R[2, 2]:
            S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            qw = (R[0, 2] - R[2, 0]) / S
            qx = (R[0, 1] + R[1, 0]) / S
            qy = 0.25 * S
            qz = (R[1, 2] + R[2, 1]) / S
        else:
            S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            qw = (R[1, 0] - R[0, 1]) / S
            qx = (R[0, 2] + R[2, 0]) / S
            qy = (R[1, 2] + R[2, 1]) / S
            qz = 0.25 * S

        return np.array([qx, qy, qz, qw])
    def check_collisions(self):

        # There are 12 links.

        # Collision Info format:
        # ((0, 0, 7, 6, -1, (0.6231421349501027, -0.20546030368880996, 0.4579269918307523), 
        #   (0.6231421349501027, -0.20546030368881, 0.45900286827236414), (-4.511815760890017e-15, 2.2559078804450087e-14, -1.0), 
        #   0.0010758764416118338, 5678.289055003103, 185.98474464217657, (0.0, 1.0, 2.2559078804450087e-14), 1407.3361669376961, 
        #   (1.0, 1.0178240730107782e-28, -4.511815760890017e-15)),)

        self.num_timesteps += 1

        for obs_id in range(len(self.obs_ids)):

            info = self.client_id.getContactPoints(self.manipulator, self.obs_ids[obs_id]) #, link_index)
            info = [pt for pt in info if self.contact_counts(pt[8])]
            if len(info) > 0:
                self.num_collisions += 1
                self.last_collision_type = "obstacle"
                c = min(info, key=lambda pt: pt[8])           # closest point (most negative distance)
                robot_is_a = c[1] == self.manipulator
                self.last_contact = {
                    "robot_link": self.link_name(c[3] if robot_is_a else c[4]),
                    "other": f"obstacle body {self.obs_ids[obs_id]}",
                    "distance": float(c[8]),                  # > 0: gap, < 0: overlap (m)
                    "position": tuple(round(float(v), 3) for v in (c[5] if robot_is_a else c[6])),
                    "sim_step": self.num_timesteps,
                    "n_points": len(info),
                }
                return

        # Self-collision (only if enabled with setup_self_collision)
        if getattr(self, "self_collision", False) and self.in_self_collision():
            self.num_collisions += 1
            self.last_collision_type = "self"

    # ------------------------------------------------------------------
    # Self-collision
    # ------------------------------------------------------------------
    READY_POSE = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])

    def setup_self_collision(self, n_samples=5000, seed=0, always_fraction=0.95, verbose=True):
        """
        Enables self-collision checking and selects the robot link pairs to check.
        Same rules as the MoveIt Setup Assistant; a pair is NOT checked if it is
          - adjacent: parent/child links (links without collision geometry,
            such as panda_link8, are skipped when following the chain)
          - in collision at the ready pose ("default")
          - in collision in >= always_fraction of random configurations ("always")
          - never in collision in n_samples random configurations ("never")
        Uses its own random generator, so the global numpy / torch random state is
        not touched. Robot joints are restored afterwards.
        """
        c, robot = self.client_id, self.manipulator
        n_joints = c.getNumJoints(robot)
        links = [l for l in [-1] + list(range(n_joints)) if c.getCollisionShapeData(robot, l)]
        parent = {j: c.getJointInfo(robot, j)[16] for j in range(n_joints)}

        def nearest_geom_ancestor(l):
            a = parent.get(l, -1)
            while a != -1 and a not in links:
                a = parent.get(a, -1)
            return a

        adjacent = {frozenset((l, nearest_geom_ancestor(l))) for l in links if l != -1}
        candidates = [(a, b) for i, a in enumerate(links) for b in links[i + 1:]
                      if frozenset((a, b)) not in adjacent]

        saved = self.get_joint_positions()

        def set_arm(q):
            for j, v in zip(self.joints, q):
                c.resetJointState(robot, j, float(v))

        def colliding(a, b):
            return len(c.getClosestPoints(robot, robot, 0.0, a, b)) > 0

        set_arm(self.READY_POSE)
        default = {pair for pair in candidates if colliding(*pair)}

        rng = np.random.default_rng(seed)
        counts = dict.fromkeys(candidates, 0)
        for _ in range(n_samples):
            set_arm(rng.uniform(self.joint_lower_limits, self.joint_upper_limits))
            for pair in candidates:
                if colliding(*pair):
                    counts[pair] += 1
        set_arm(saved)

        always = {pair for pair, n in counts.items() if n >= always_fraction * n_samples}
        never = {pair for pair, n in counts.items() if n == 0}
        self.self_collision_pairs = [pair for pair in candidates
                                     if pair not in default and pair not in always and pair not in never]
        self.self_collision = True
        if verbose:
            print(f"Self-collision: {len(links)} links with geometry, {len(candidates)} non-adjacent pairs; "
                  f"excluded {len(default)} default, {len(always - default)} always, "
                  f"{len(never)} never -> checking {len(self.self_collision_pairs)} pairs: "
                  f"{self.self_collision_pairs}")
        return self.self_collision_pairs

    def contact_counts(self, distance):
        """Does a contact point at this distance (m) count as a collision?
        contact_rule 'reported' (default): every point PyBullet reports, including
                                           small positive gaps (the original rule).
        contact_rule 'overlap'           : only points where the shapes overlap by
                                           more than contact_tolerance (m)."""
        if getattr(self, "contact_rule", "reported") == "reported":
            return True
        return distance < -getattr(self, "contact_tolerance", 0.0)

    def in_self_collision(self):
        """True if any checked link pair overlaps at the current joint state."""
        c, robot = self.client_id, self.manipulator
        for a, b in getattr(self, "self_collision_pairs", []):
            pts = [q for q in c.getClosestPoints(robot, robot, 0.0, a, b) if self.contact_counts(q[8])]
            if pts:
                pt = min(pts, key=lambda q: q[8])
                self.last_contact = {
                    "robot_link": self.link_name(a),
                    "other": f"robot {self.link_name(b)}",
                    "distance": float(pt[8]),
                    "position": tuple(round(float(v), 3) for v in pt[5]),
                    "sim_step": getattr(self, "num_timesteps", 0),
                    "n_points": len(pts),
                }
                return True
        return False

    def link_name(self, link_index):
        """Robot link index -> name (-1 is the base)."""
        if link_index == -1:
            return self.client_id.getBodyInfo(self.manipulator)[0].decode("utf-8")
        return self.client_id.getJointInfo(self.manipulator, link_index)[12].decode("utf-8")


    """
    Corrected dynamics-based trajectory execution / benchmarking code for the
    Franka Panda in PyBullet.

    Changes from the original "official" version are marked with `# FIX:` comments
    so you can trace each change back to the issue it addresses.
    """


    # NOTE: this assumes the rest of the class (self.manipulator, self.joints,
    # self.client_id, self.joint_lower_limits, self.joint_upper_limits,
    # self.timestep, self.check_collisions(), etc.) is defined elsewhere in
    # your class, exactly as in your original code. Only the methods below
    # are modified.

    # ------------------------------------------------------------------
    # Real Franka Panda actuator limits (from Franka's data sheet).
    # FIX #6: previously positionGains=1 with no forces/velocity limits
    # specified, so the "dynamics" didn't correspond to the real robot.
    # Make these explicit and centralized so they can be cited/justified
    # in the paper's methods section.
    # ------------------------------------------------------------------
    JOINT_MAX_TORQUE = np.array([87, 87, 87, 87, 12, 12, 12])       # Nm
    JOINT_MAX_VELOCITY = np.array([2.175, 2.175, 2.175, 2.175,
                                     2.61, 2.61, 2.61])              # rad/s
    POSITION_GAIN = 0.3    
    VELOCITY_GAIN = 1.0      # Kd, was unset (defaulted to 0.1 in PyBullet)

    
    def move_joints(self, target_joint_pos, speed=0.01, timeout=10, step_checks=True):
        """
        step_checks=False: no collision checks while moving or settling, even
        when benchmarking (used by the waypoint-only benchmark).

        Move joints toward target_joint_pos using position-controlled motors,
        subject to real dynamics (gravity, inertia, contact).

        FIX #1: timeout is now expressed in simulation steps, not wall-clock
        time, so results are reproducible regardless of machine load.
        FIX #2: collision-triggered aborts are now reported distinctly from
        timeouts instead of falling through to a misleading "timeout" message.
        FIX #7: speed is documented relative to per-joint velocity limits;
        caller is responsible for keeping speed*240 under JOINT_MAX_VELOCITY.
        """
        max_steps = int(timeout / self.timestep)
        all_joints = []
        collided = False

        for _ in range(max_steps):
            current_joint_pos = self.get_joint_positions()
            error = target_joint_pos - current_joint_pos

            if np.all(np.abs(error) < 1e-2):
                # Converged — let it settle and do a final collision check.
                for _ in range(10):
                    self.client_id.stepSimulation()
                    if self.benchmarking and step_checks:
                        self.check_collisions()
                        if self.num_collisions > 0:
                            collided = True
                            break
                if collided:
                    print("Aborted during settling: COLLISION detected.")
                    return False, all_joints
                return True, all_joints

            norm = np.linalg.norm(error)
            vel_dir = error / norm if norm > 0 else np.zeros_like(error)
            next_joint_pos = current_joint_pos + vel_dir * speed
            all_joints.append(next_joint_pos)

            self.client_id.setJointMotorControlArray(
                bodyIndex=self.manipulator,
                jointIndices=self.joints,
                controlMode=p.POSITION_CONTROL,
                targetPositions=next_joint_pos,
                positionGains=np.full(len(self.joints), self.POSITION_GAIN),
                velocityGains=np.full(len(self.joints), self.VELOCITY_GAIN),
                forces=self.JOINT_MAX_TORQUE,
            )

            self.client_id.stepSimulation()

            # FIX #3: this is now the ONLY collision check per step — the
            # duplicate check that used to also run inside benchmark_trajectory
            # right after calling move_joints has been removed (see below),
            # so num_collisions is no longer double-incremented per step.
            if self.benchmarking and step_checks:
                self.check_collisions()
                if self.num_collisions > 0:
                    print("Aborting due to COLLISION.")
                    return False, all_joints

        # Only reached if we ran out of steps without converging or colliding.
        print(f"Warning: move_joints exceeded {timeout}s ({max_steps} steps) "
              f"without converging. Skipping.")
        return False, all_joints

    def go_home(self):
        for joint_ind in self.joints:
            self.client_id.resetJointState(self.manipulator, joint_ind, 0)
        self.client_id.performCollisionDetection()

    def non_arm_joints(self):
        """Movable robot joints that are not part of the 7-joint arm (the fingers)."""
        c, r = self.client_id, self.manipulator
        return [j for j in range(c.getNumJoints(r))
                if c.getJointInfo(r, j)[2] != p.JOINT_FIXED and j not in self.joints]

    def reset_robot(self, finger_position=0.0, finger_force=20.0):
        """
        Puts EVERY movable robot joint back to the same state: arm joints at 0 (as
        go_home), finger joints at finger_position (0.0 = as loaded), all velocities 0.
        The fingers are also held there with position control during dynamic
        execution, so they cannot drift. Call at the start of every problem so a
        problem never depends on what earlier problems did.

        Returns the finger positions found BEFORE the reset (to detect carry-over).
        """
        c, r = self.client_id, self.manipulator
        fingers = self.non_arm_joints()
        before = [c.getJointState(r, j)[0] for j in fingers]
        for j in self.joints:
            c.resetJointState(r, j, 0.0, targetVelocity=0.0)
        for j in fingers:
            c.resetJointState(r, j, finger_position, targetVelocity=0.0)
        if fingers:
            c.setJointMotorControlArray(
                bodyIndex=r, jointIndices=fingers, controlMode=p.POSITION_CONTROL,
                targetPositions=[finger_position] * len(fingers),
                forces=[finger_force] * len(fingers))
        c.performCollisionDetection()
        return before

    def execute_trajectory(self, trajectory):
        """Interactive/GUI execution — sleep here is appropriate since this
        function exists purely for visualization, not benchmarking."""
        for i, joint_ind in enumerate(self.joints):
            self.client_id.resetJointState(self.manipulator, joint_ind, trajectory[i, 0])

        _ = input("Press Enter to execute trajectory")

        for i in range(1, trajectory.shape[-1]):
            time.sleep(0.4)
            target_joints = trajectory[:, i]

            if np.any(target_joints <= self.joint_lower_limits) or \
               np.any(target_joints >= self.joint_upper_limits):
                print("Joint Limits Exceeded")

            self.move_joints(target_joints)
            # FIX #9: removed the redundant extra stepSimulation() call here —
            # move_joints() already advances the sim as far as needed
            # (including settling steps on convergence).

    def benchmark_trajectory(self, trajectory, return_info=False, verbose=True, mode=None):
        """
        Benchmark a trajectory of shape (n_joints, N).

        mode = "continuous"          : dynamic execution (PID control, gravity, contact);
                                       collisions checked at every simulation step
        mode = "waypoints"           : the SAME dynamic execution, but collisions are
                                       counted only when the robot is at a waypoint
        mode = "waypoints_kinematic" : no motion; the robot is teleported to each
                                       waypoint and checked there
        mode = None                  : use self.collision_check_mode (default "continuous")

        Returns success (int 0/1), or (success, info) if return_info=True.
        """
        if mode is None:
            mode = getattr(self, "collision_check_mode", "continuous")
        if mode == "continuous":
            return self._benchmark_continuous(trajectory, return_info=return_info, verbose=verbose)
        if mode == "waypoints":
            return self._benchmark_waypoints_dynamic(trajectory, return_info=return_info, verbose=verbose)
        if mode == "waypoints_kinematic":
            return self._benchmark_waypoints_kinematic(trajectory, return_info=return_info, verbose=verbose)
        raise ValueError(f"unknown collision check mode {mode!r} "
                         f"(use 'continuous', 'waypoints' or 'waypoints_kinematic')")

    def _benchmark_waypoints_dynamic(self, trajectory, return_info=False, verbose=True):
        """
        Same dynamic execution as the continuous benchmark (PID control, gravity,
        contact, same joint-limit rule), but collisions are counted only when the
        robot is AT a waypoint: once after the start pose has settled, and once
        after each waypoint is reached (after move_joints' settling steps).
        Motion between waypoints is not checked.

        Obstacles are still solid in the simulation: if the arm hits one between
        two waypoints it is pushed aside or blocked, and if it then cannot reach
        the next waypoint the run fails with reason "timeout".
        info["sim_steps"] counts waypoint checks in this mode, not simulation steps.
        """
        traj = np.asarray(trajectory, dtype=float)
        n_joints = len(self.joints)
        if traj.ndim != 2 or traj.shape[0] != n_joints or traj.shape[1] < 2:
            raise ValueError(
                f"trajectory must have shape ({n_joints}, N) with N >= 2, "
                f"got {traj.shape}")

        info = {
            "reason": None,
            "failed_waypoint": None,
            "n_waypoints": traj.shape[1],
            "sim_steps": 0,
            "sim_time": 0.0,
            "waypoint_steps": [],
        }

        # --- Joint limits: same strict rule as the continuous benchmark ---
        lower = np.asarray(self.joint_lower_limits, dtype=float)[:, None]
        upper = np.asarray(self.joint_upper_limits, dtype=float)[:, None]
        bad = np.any((traj[:, 1:] <= lower) | (traj[:, 1:] >= upper), axis=0)
        if np.any(bad):
            info["reason"] = "joint_limit"
            info["failed_waypoint"] = int(np.argmax(bad)) + 1
            if verbose:
                print(f"Joint limits exceeded at waypoint {info['failed_waypoint']}.")
            return (0, info) if return_info else 0

        self.benchmarking = True
        try:
            self.num_timesteps = 0
            self.num_collisions = 0

            # --- Reset and hold the start pose (same as the continuous benchmark) ---
            for i, joint_ind in enumerate(self.joints):
                self.client_id.resetJointState(
                    self.manipulator, joint_ind, traj[i, 0], targetVelocity=0.0)
            self.client_id.setJointMotorControlArray(
                bodyIndex=self.manipulator,
                jointIndices=self.joints,
                controlMode=p.POSITION_CONTROL,
                targetPositions=traj[:, 0],
                positionGains=np.full(n_joints, self.POSITION_GAIN),
                velocityGains=np.full(n_joints, self.VELOCITY_GAIN),
                forces=self.JOINT_MAX_TORQUE,
            )
            for _ in range(10):
                self.client_id.stepSimulation()

            # --- Check at waypoint 0 (start pose) ---
            self.check_collisions()
            if self.num_collisions > 0:
                info["reason"], info["failed_waypoint"] = "collision", 0
                if verbose:
                    print("Collision at the start pose.")

            # --- Execute; check only after each waypoint is reached ---
            if info["reason"] is None:
                for k in range(1, traj.shape[1]):
                    reached, _ = self.move_joints(traj[:, k], step_checks=False)
                    if not reached:
                        info["reason"], info["failed_waypoint"] = "timeout", k
                        break
                    self.check_collisions()          # contacts after settling at waypoint k
                    if self.num_collisions > 0:
                        info["reason"], info["failed_waypoint"] = "collision", k
                        if verbose:
                            print(f"Collision at waypoint {k}.")
                        break
        finally:
            self.benchmarking = False

        info["sim_steps"] = self.num_timesteps
        if info["reason"] == "collision":
            info["collision_type"] = getattr(self, "last_collision_type", "obstacle")
            info["contact"] = getattr(self, "last_contact", None)
        success = int(info["reason"] is None and self.num_collisions == 0)
        return (success, info) if return_info else success

    def _benchmark_waypoints_kinematic(self, trajectory, return_info=False, verbose=True):
        """
        Waypoint-only benchmark (kinematic, the former "teleoperation-based" version):
        teleports the robot to every waypoint 0..N-1 and checks contacts with the
        obstacles there. Motion BETWEEN waypoints is not checked.

        Same rules as the original commented-out version:
        1. every waypoint 0..N-1 strictly inside the joint limits (failure otherwise)
        2. no manipulator/obstacle contact at any waypoint
        """
        traj = np.asarray(trajectory, dtype=float)
        n_joints = len(self.joints)
        if traj.ndim != 2 or traj.shape[0] != n_joints or traj.shape[1] < 2:
            raise ValueError(
                f"trajectory must have shape ({n_joints}, N) with N >= 2, "
                f"got {traj.shape}")

        info = {
            "reason": None,
            "failed_waypoint": None,
            "n_waypoints": traj.shape[1],
            "sim_steps": 0,           # here: number of waypoints checked
            "sim_time": 0.0,          # no simulated motion in this mode
            "waypoint_steps": [],
        }

        self.benchmarking = True
        try:
            self.num_collisions = 0
            self.num_timesteps = 0
            for i in range(traj.shape[1]):
                target_joints = traj[:, i]

                # 1. Joint limit check
                if np.any(target_joints <= self.joint_lower_limits) or \
                   np.any(target_joints >= self.joint_upper_limits):
                    if verbose:
                        print(f"Joint limits exceeded at waypoint {i}.")
                    self.num_collisions += 1
                    info["reason"], info["failed_waypoint"] = "joint_limit", i
                    break

                # 2. Kinematic teleportation
                for j, joint_ind in enumerate(self.joints):
                    self.client_id.resetJointState(self.manipulator, joint_ind, target_joints[j])

                # 3. Collision check at this waypoint
                self.client_id.performCollisionDetection()
                self.check_collisions()

                # 4. Early exit
                if self.num_collisions > 0:
                    info["reason"], info["failed_waypoint"] = "collision", i
                    break
        finally:
            self.benchmarking = False

        info["sim_steps"] = self.num_timesteps
        if info["reason"] == "collision":
            info["collision_type"] = getattr(self, "last_collision_type", "obstacle")
            info["contact"] = getattr(self, "last_contact", None)
        success = int(self.num_collisions == 0)
        return (success, info) if return_info else success

    def _benchmark_continuous(self, trajectory, return_info=False, verbose=True):
        """
        Headless dynamics-based benchmark: executes `trajectory` waypoint by
        waypoint with PID position control under gravity and contact.
    
        trajectory: array of shape (n_joints, N), N >= 2. Column 0 is the start.
                    N may differ from 50 (e.g. after boundary bridging).
    
        Success requires ALL of:
        1. every waypoint 1..N-1 strictly inside the joint limits
        2. every waypoint reached (a move_joints timeout is a FAILURE)
        3. no manipulator/obstacle contact at any simulated step,
            including the settling steps at the start pose
    
        Returns:
        success (int 0/1), or (success, info) if return_info=True.
        info["reason"] is one of: None, "joint_limit", "collision", "timeout".
        """
        traj = np.asarray(trajectory, dtype=float)
        n_joints = len(self.joints)
        if traj.ndim != 2 or traj.shape[0] != n_joints or traj.shape[1] < 2:
            raise ValueError(
                f"trajectory must have shape ({n_joints}, N) with N >= 2, "
                f"got {traj.shape}")
    
        info = {
            "reason": None,          # why it failed (None = success)
            "failed_waypoint": None, # waypoint index where it failed
            "n_waypoints": traj.shape[1],
            "sim_steps": 0,
            "sim_time": 0.0,
            "waypoint_steps": [],    # sim steps spent on each waypoint 1..N-1
        }
    
        # --- 1. Joint limits (same strict rule as before, checked up front) ---
        lower = np.asarray(self.joint_lower_limits, dtype=float)[:, None]
        upper = np.asarray(self.joint_upper_limits, dtype=float)[:, None]
        targets = traj[:, 1:]
        bad = np.any((targets <= lower) | (targets >= upper), axis=0)
        if np.any(bad):
            info["reason"] = "joint_limit"
            info["failed_waypoint"] = int(np.argmax(bad)) + 1
            if verbose:
                print(f"Joint limits exceeded at waypoint {info['failed_waypoint']}.")
            return (0, info) if return_info else 0
    
        self.benchmarking = True
        try:
            self.num_timesteps = 0
            self.num_collisions = 0
    
            # --- Reset to the start pose with zero velocity ---
            for i, joint_ind in enumerate(self.joints):
                self.client_id.resetJointState(
                    self.manipulator, joint_ind, traj[i, 0], targetVelocity=0.0)
    
            # --- Hold the start pose with the same gains move_joints uses ---
            # (positionGains=0 only damped velocity and let the arm sag)
            self.client_id.setJointMotorControlArray(
                bodyIndex=self.manipulator,
                jointIndices=self.joints,
                controlMode=p.POSITION_CONTROL,
                targetPositions=traj[:, 0],
                positionGains=np.full(n_joints, self.POSITION_GAIN),
                velocityGains=np.full(n_joints, self.VELOCITY_GAIN),
                forces=self.JOINT_MAX_TORQUE,
            )
    
            # --- Settle; contacts here count (the robot is at the start pose).
            # Stepping before the first check also flushes stale contact points
            # left over from the previous trajectory.
            for _ in range(10):
                self.client_id.stepSimulation()
                self.check_collisions()
                if self.num_collisions > 0:
                    info["reason"] = "collision"
                    info["failed_waypoint"] = 0
                    if verbose:
                        print("Collision at the start pose.")
                    break
    
            # --- 2./3. Execute every waypoint ---
            if info["reason"] is None:
                for k in range(1, traj.shape[1]):
                    steps_before = self.num_timesteps
                    reached, _ = self.move_joints(traj[:, k])
                    info["waypoint_steps"].append(self.num_timesteps - steps_before)
                    if not reached:
                        # move_joints returns False for both collision and timeout
                        info["reason"] = ("collision" if self.num_collisions > 0
                                        else "timeout")
                        info["failed_waypoint"] = k
                        break
        finally:
            self.benchmarking = False
    
        info["sim_steps"] = self.num_timesteps
        if info["reason"] == "collision":
            info["collision_type"] = getattr(self, "last_collision_type", "obstacle")
            info["contact"] = getattr(self, "last_contact", None)
        info["sim_time"] = self.num_timesteps * self.timestep
    
        success = int(info["reason"] is None and self.num_collisions == 0)
        return (success, info) if return_info else success

