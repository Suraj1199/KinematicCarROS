
import gymnasium as gym
from stable_baselines3 import SAC
# from stable_baselines3.common.env_util import make_vec_env
# from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.env_checker import check_env
import rospy
import numpy as np
from sys import argv, exit
from threading import Thread
from nav_msgs.msg import Path, OccupancyGrid
from geometry_msgs.msg import PoseStamped, PointStamped, Quaternion
from tf.transformations import euler_from_quaternion, quaternion_from_euler

get_yaw = lambda o: euler_from_quaternion([o.x, o.y, o.z, o.w])[-1]
euclidean = lambda p, q: np.sqrt((np.subtract(p, q) ** 2).sum())

class KinematicCar(gym.Env):
    max_velocity = 3
    min_velocity = -2
    min_steering_angle = -np.pi / 3
    max_steering_angle = np.pi / 3
    min_goal_proximity = 1.5
    max_deviation = 0.25
    reward_baseline = 4
    coefficients = [3, 0.25, 0.5, 0.1]

    def __init__(self, render_mode='human',
                 velocity_range = (0.5, 2), 
                 steering_angle_range = (-45, 45),
                 sampling_time = 0.05,
                 front_wheelbase = 0.1,
                 rear_wheelbase = 0.1):
        super().__init__()    
        rospy.init_node('kinematic_car_ros')
        self.velocity_range = np.array([
            max(velocity_range[0], self.min_velocity),
            min(velocity_range[1], self.max_velocity)
        ])
        self.steering_angle_range = np.array([
            max(np.radians(steering_angle_range[0]), self.min_steering_angle),
            min(np.radians(steering_angle_range[1]), self.max_steering_angle)
        ])
        self.sampling_time = sampling_time
        self.Lf = front_wheelbase
        self.Lr = rear_wheelbase
        self.L = self.Lf + self.Lr
        # self.render_mode = render_mode
        self.current_state = np.zeros(6)
        # self.previous_state = self.current_state
        self.goal_state = None
        self.target_vel = None
        self.trajectory = None
        try:
            print("... waiting for data from topic", argv[1])
            map_msg = rospy.wait_for_message(argv[1], OccupancyGrid, timeout=5)
            print("received map ... creating grid ...", end="\r")
            self._x_min = map_msg.info.origin.position.x
            self._y_min = map_msg.info.origin.position.y
            self._resolution = map_msg.info.resolution
            self._x_max = self._x_min + map_msg.info.width * self._resolution
            self._y_max = self._y_min + map_msg.info.height * self._resolution
            self.grid = np.array(map_msg.data, dtype=np.uint8).reshape(map_msg.info.height, map_msg.info.width)
            print("received map ... creating grid ... done")
        except IndexError:
            print(f'command line argument for map topic was not provided\nUsage: python3 {argv[0]} </map_topic>')
            exit()
        except Exception as e:
            print(e, "\n... execution stopped")
            exit()
        self.observation_space = gym.spaces.Box(
            low=np.array([self._x_min, self._y_min, -np.pi, 0, -np.pi, -10], dtype=np.float32), 
            high=np.array([self._x_max, self._y_max, np.pi, 255, np.pi, 10], dtype=np.float32)
        )
        self.action_space = gym.spaces.Box(
            low=np.array([self.velocity_range[0], self.steering_angle_range[0]], dtype=np.float32), 
            high=np.array([self.velocity_range[1], self.steering_angle_range[1]], dtype=np.float32)
        )
        # self.action_space = gym.spaces.Box(
        #     low=[self.throttle_range[0], self.steering_range[0]], 
        #     high=[self.throttle_range[1], self.steering_range[1]]
        # )
        self.pose_pub = rospy.Publisher("rl_car_pose", PoseStamped, queue_size=10)
        # self.goal_pub = rospy.Publisher("move_base_simple/goal", PoseStamped, queue_size=1)
        self.goal_pub = rospy.Publisher("clicked_point", PointStamped, queue_size=1)
        self.__publisher_thread = Thread(target=self._publish_current_pose)
        self.__publisher_thread.start()


    def kinematic_model_predict(self, action):
        velocity, steering = action
        x_pos, y_pos, yaw = self.current_state[:3]
        slip = np.arctan(self.Lr * np.tan(steering) / self.L)
        x_pos += velocity * np.cos(yaw + slip) * self.sampling_time
        y_pos += velocity * np.sin(yaw + slip) * self.sampling_time
        yaw += velocity * np.tan(steering) * np.cos(slip) / self.L * self.sampling_time
        return x_pos, y_pos, yaw

    def step(self, action):
        terminated, truncated, info = False, False, {'msg': None}
        x_pos, y_pos, yaw = self.kinematic_model_predict(action)
        i = int(x_pos - self._x_min / self._resolution)
        j = int(y_pos -self._y_min / self._resolution)
        self.current_state[:4] = x_pos, y_pos, yaw, self.grid[j, i]
        heading_error, cross_track_error = self._calculate_path_errors()
        if cross_track_error is not None:
            self.current_state[4:] = heading_error, cross_track_error
        else:
            terminated, reward = True, 0
            info['msg'] = 'NO reference pose received ... terminated'
            return self.current_state, reward, terminated, truncated, info
        # self.previous_state = self.current_state
        # distance_covered = euclidean(self.current_state[:-1], self.previous_state[:-1])
        # velocity = distance_covered / self.sampling_time
        velocity_error = self.target_vel - action[0] # input velocity at index 0
        # reward = abs(c1 * -cross_track_error + c2 * -heading_error + c3 * -velocity_error)
        errors = np.square([cross_track_error , heading_error, velocity_error, 1])
        reward = 1 / (self.coefficients * errors).sum() - self.reward_baseline
        i = int((x_pos - self._x_min) / self._resolution)
        j = int((y_pos - self._y_min) / self._resolution)
        if self.grid[j, i] > 5:
            terminated = True
            reward -= 25   
            info['msg'] = 'unsafe area... terminated'
        if euclidean(self.current_state[:2], self.goal_state[:-1]) < 0.1:
            terminated = True
            info['msg'] = 'goal reached ... terminated'
            reward += 100
        if abs(cross_track_error) > self.max_deviation:
            truncated = True
            info['msg'] = 'out of track .. truncated'
            # reward -= 0.25
        
        return self.current_state.astype(np.float32), reward, terminated, truncated, info
        # return self.current_state, reward, terminated or truncated, info
    
    def _reset_start_and_goal(self, tries=100, random_start=True):
        # goal_msg = PoseStamped()
        goal_msg = PointStamped()
        goal_msg.header.frame_id = "map"
        goal_msg.header.stamp = rospy.Time.now()
        for _ in range(tries):
            if random_start:
                s_i = np.random.randint(0, len(self.grid[0]))
                s_j = np.random.randint(0, len(self.grid))
                s_w = np.radians(np.random.randint(-180, 180))
                s_x = s_i * self._resolution + self._x_min
                s_y = s_j * self._resolution + self._y_min
            else:
                s_x, s_y, s_w = self.current_state[:3]
                s_i = int(-self._x_min / self._resolution)
                s_j = int(-self._y_min / self._resolution)
            g_i = np.random.randint(0, len(self.grid[0]))
            g_j = np.random.randint(0, len(self.grid))
            # g_w = np.radians(np.random.randint(0, 360))
            g_x = g_i * self._resolution + self._x_min
            g_y = g_j * self._resolution + self._y_min
            dist = euclidean([s_x, s_y], [g_x, g_y])    
            if self.grid[s_j, s_i] == 0 and self.grid[g_j, g_i] == 0 and dist > self.min_goal_proximity:
                # print('[', K, '] indices', i, j, '\ncoords', x_new, y_new)
                self.current_state[:4] = s_x, s_y, s_w, self.grid[s_j, s_i]
                #     goal_msg.pose.position.x = g_x
                #     goal_msg.pose.position.y = g_y
                #     q = quaternion_from_euler(0, 0, g_w)
                #     goal_msg.pose.orientation = Quaternion(*q)
                goal_msg.point.x = g_x
                goal_msg.point.y = g_y
                self.goal_pub.publish(goal_msg)
                rospy.sleep(0.5)
                return
        raise Exception('WARNING: try limit exceeded while finding safe coordinates ... increase limit and rerun')
        # i = np.random.randint(0, self.min_goal_points)
        # x_new, y_new = self.goal_coordinates[i]
        
    def _reset_trajectory(self, random_start=False):
        self.trajectory = None
        while self.trajectory is None and not rospy.is_shutdown():
            try:
                self._reset_start_and_goal(random_start=random_start)
                self.trajectory = rospy.wait_for_message('global_path', Path, timeout=2)
                if len(self.trajectory.poses) == 0:
                    self.trajectory = None
                    continue
            except Exception as e:
                print(e, "\nno path planned ... retrying")
                continue
            rospy.sleep(0.1)

    def reset(self, seed=None, random_start=True):
        super().reset(seed=seed)
        # x_cur, y_cur = self.current_state[:-1]
        # i = int((x_cur - self._x_min) / self._resolution)
        # j = int((y_cur - self._y_min) / self._resolution)
        # if self.grid[j, i] != 0:
        #     self.current_state = np.zeros(3)
        self.target_vel = np.random.choice(np.linspace(*self.velocity_range, 7))
        self._reset_trajectory(random_start=random_start)
        x_pos = self.trajectory.poses[-1].pose.position.x
        y_pos = self.trajectory.poses[-1].pose.position.y
        yaw = get_yaw(self.trajectory.poses[-1].pose.orientation)
        self.goal_state = np.array([x_pos, y_pos, yaw], dtype=np.float64)
        return self.current_state.astype(np.float32), {'msg': None}


    # def update_current_state(self, msg):
    #     x_pos = msg.pose.position.x
    #     y_pos = msg.pose.position.y
    #     yaw = get_yaw(msg.pose.orientation)
    #     self.previous_state = self.current_state
    #     self.current_state = np.array([x_pos, y_pos, yaw])

    # def update_target_velocity(self, msg):
    #     self.target_vel = msg.data
    
    def _calculate_path_errors(self):
        # TODO - rewrite sign calculation in a more pythonic way
        ref_pose = PoseStamped()
        ref_pose.header.frame_id = "map"
        try:
            rospy.sleep(0.1)
            ref_pose = rospy.wait_for_message('reference_pose', PoseStamped, timeout=1)
        except:
            return None, None 
        x_ref = ref_pose.pose.position.x
        y_ref = ref_pose.pose.position.y
        yaw_ref = get_yaw(ref_pose.pose.orientation)
        x_cur, y_cur, yaw_cur = self.current_state[:3]
        cross_track_error = euclidean([x_ref, y_ref], [x_cur, y_cur]) 
        dist = cross_track_error
        e_x = x_cur - x_ref + dist * np.cos(yaw_ref + np.pi / 2)
        e_y = y_cur - y_ref + dist * np.sin(yaw_ref + np.pi / 2)
        right = e_x ** 2 + e_y ** 2
        e_x = x_cur - x_ref + dist * np.cos(yaw_ref - np.pi / 2)
        e_y = y_cur - y_ref + dist * np.sin(yaw_ref - np.pi / 2)
        left = e_x ** 2 + e_y ** 2
        if right < left: direction = 1
        else: direction = -1
        cross_track_error *= direction
        heading_error = yaw_ref - yaw_cur
        return heading_error, cross_track_error

    def _publish_current_pose(self):
        current_pose = PoseStamped()
        current_pose.header.frame_id = "map"
        while not rospy.is_shutdown():
            x_pos, y_pos, yaw = self.current_state[:3]
            current_pose.header.stamp = rospy.Time.now()
            current_pose.header.seq += 1
            current_pose.pose.position.x = x_pos
            current_pose.pose.position.y = y_pos
            quat = quaternion_from_euler(0, 0, yaw)
            current_pose.pose.orientation = Quaternion(*quat)
            self.pose_pub.publish(current_pose)
            rospy.sleep(0.01)

    def render(self):
        pass

    def close(self):
        super().close()
        rospy.signal_shutdown("gym environment was closed")

if __name__ == "__main__":
    env = KinematicCar()
    # check_env(env) # if changes are made to the above class then uncomment

    # vec_env = make_vec_env(env, n_envs=4, seed=0, vec_env_cls=SubprocVecEnv)
    # model = SAC("MlpPolicy", vec_env, verbose=1)

    # model = SAC("MlpPolicy", env, verbose=1)
    # model.learn(total_timesteps=25_000)
    # model.save(f"ttc_{'final'}")
    
    model = SAC.load("ttc_final", env=env)

    observation, info = env.reset(random_start=False)
    i = 0
    for _ in range(100):
        # action = [env.target_vel, 0] #env.action_space.sample()
        action, _state = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = env.step(action)
        print(' step', i, ':', round(reward, 3))
        if info['msg'] is not None:
            print('INFO:', info['msg'])
        i += 1
        rospy.sleep(0.1)
        if terminated or truncated:
            observation, info = env.reset()
            print('---- reset ----')
            rospy.sleep(1) 
            i = 0
    print('finished')
    
    # obs = vec_env.reset()
    # for _ in range(1000):
    #     action, _states = model.predict(obs)
    #     obs, rewards, dones, info = vec_env.step(action)
    #     vec_env.render()
    
    env.close()
    # vec_env.close()