#! /usr/bin/env python3

import rospy
import numpy as np
from std_msgs.msg import Float64
from nav_msgs.msg import OccupancyGrid, Path
from geometry_msgs.msg import PoseStamped, PointStamped, Quaternion, PoseWithCovarianceStamped
from tf.transformations import euler_from_quaternion, quaternion_from_euler
from tf import TransformListener, ExtrapolationException, LookupException
from simulate_kinematic_car_ros import get_pressed_key
from heapq import heappop, heappush
from threading import Thread
from sys import argv, exit 
import numpy as np
import cv2 as cv

planning_speed = 5
planning_epsilon = 10
global_path = Path()
global_path.header.frame_id = "map"
path_list, index, pose_msg, path_reset = [], 1, None, True

get_yaw = lambda o: euler_from_quaternion([o.x, o.y, o.z, o.w])[-1]
heuristic = lambda p, q: (np.subtract([p.x, p.y], [q.x, q.y]) ** 2).sum()

def update_pose(msg):
    global path_list, index, transformer, pose_msg
    try: 
        msg.pose.covariance
        p = PoseStamped()
        p.header = msg.header
        p.pose = msg.pose.pose
        msg = p
    except: pass
    if msg.header.frame_id != "map":
        try: pose_msg = transformer.transformPose("map", msg)
        except: 
            print('yes')
            return
    pose_msg = msg
    
    if index >= len(path_list): 
        if len(path_list) > 0:
             print("... reached end of path", end="\r")
        return 
    pos = pose_msg.pose.position
    yaw = get_yaw(pose_msg.pose.orientation)
    cur = np.array([pos.x, pos.y, yaw])       
    p1, p2 = path_list[index - 1: index + 1]
    l2 = np.sum((p1[:-1] - p2[:-1]) ** 2)
    scale = np.sum((cur[:-1] - p1[:-1]) * (p2[:-1] - p1[:-1])) / l2 
    if scale > 1: index += 1
    if index > 1 and scale < 0: index -= 1
    ref_x, ref_y, _ = p1 + max(0, min(1, scale)) * (p2 - p1)
    ref = PoseStamped()
    ref.header = pose_msg.header
    ref.pose.position.x = ref_x
    ref.pose.position.y = ref_y
    ref.pose.orientation = Quaternion(*quaternion_from_euler(0, 0, p2[2]))
    ref_pose_pub.publish(ref)

class Node:
    def __init__(self, x, y, theta):
        self.x = x
        self.y = y
        self.theta = theta
 
    def get_neighbors(self, n_neighbors=6, distance=5, low=-30, high=30, precision=0):
        x, y, theta = self.x, self.y, self.theta
        neighbors = []
        delta = int((high - low) / n_neighbors)
        for i in range(n_neighbors + 1):
            theta_next = theta + (-1) ** i * ((i + 1) // 2) * delta
            x_next = round(x + distance * np.cos(theta_next  * np.pi / 180))
            y_next = round(y + distance * np.sin(theta_next  * np.pi / 180))
            neighbors.append(Node(x_next, y_next, theta_next))
        return neighbors

    def __lt__(self, other):
        return abs(self.theta) < abs(other.theta)
    
    def __repr__(self):
        return f"Node(x = {self.x}, y = {self.y}, theta = {self.theta})"

def hybrid_a_star_planner(grid, start, goal, velocity, epsilon, backward=False):
    global resolution, origin
    info = ''
    if len(grid) == 0 or grid is None: 
        info += 'no grid was provided'
    else:
        if not (0 <= start.x < len(grid[0]) and 0 <= start.y < len(grid)):   
            info += 'start out of bounds, '
        elif grid[start.y, start.x] != 0:
            info += 'unsafe start provided, '
        if not (0 <= goal.x < len(grid[0]) and 0 <= goal.y < len(grid)):
            info += 'goal out of bounds, '
        elif grid[goal.y, goal.x] != 0:
            info += 'unsafe goal provided'
    if len(info) != 0:
        print('\nWarning:', info, ' NO path planned')
        return []
    start_copy = Node(start.x, start.y, start.theta)
    goal_copy = Node(goal.x, goal.y, goal.theta)
    if goal.theta is not None and backward: 
        goal_copy.theta -= 180
        start_copy, goal_copy = goal_copy, start_copy
    frontier, path = [], []
    m, n = len(grid), len(grid[0])
    heappush(frontier, [0, start_copy])
    came_from, cost_so_far = {}, {}
    came_from[start_copy] = None
    cost_so_far[start_copy] = 0
#     p = PoseStamped()
#     p.header.frame_id = "map"
    while frontier:
        _, current = heappop(frontier)
#         p.pose.position.x = (current.x * resolution) + origin.x
#         p.pose.position.y = (current.y * resolution) + origin.y
#         q = quaternion_from_euler(0, 0, current.theta * np.pi / 180)
#         p.pose.orientation = Quaternion(*q)
#         planner_pose_pub.publish(p)
        if heuristic(current, goal_copy) <= epsilon:
            if not goal_copy.theta:
                goal_copy.theta = current.theta
            while current != start_copy:
                if backward:
                    current.theta -= 180
                    
                path.append(current)
                current = came_from[current]
            if backward:
                start_copy.theta -= 180
            path.append(start_copy)
            if not backward: path.reverse()
            break
        for next in current.get_neighbors():
            if 0 <= next.x < m and 0 <= next.y < n and grid[next.y, next.x] == 0:
                new_cost = cost_so_far[current] + 1 # change 1 to edge weight
                if next not in cost_so_far or new_cost < cost_so_far[next]:
                    cost_so_far[next] = new_cost
                    priority = new_cost + heuristic(next, goal_copy)
                    heappush(frontier, [priority, next])
                    came_from[next] = current
    return path


def bidirectional_hybrid_a_star_planner(grid, start, goal, velocity, epsilon=3, alpha=0.5):
#     heuristic_fwd = lambda p, q: alpha * heuristic(p, q) + (1 - alpha) * heuristic(p, goal)
#     heuristic_bkw = lambda p, q: alpha * heuristic(p, q) + (1 - alpha) * heuristic(p, start)
    heuristic_fwd = heuristic_bkw = heuristic
    info = ''
    if len(grid) == 0 or grid is None: 
        info += 'no grid was provided'
    else:
        if not (0 <= start.x < len(grid[0]) and 0 <= start.y < len(grid)):    
            info += 'start out of bounds, '
        elif grid[start.y, start.x] != 0:
            info += 'unsafe start provided, '
        if not (0 <= goal.x < len(grid[0]) and 0 <= goal.y < len(grid)):
            info += 'goal out of bounds, '
        elif grid[goal.y, goal.x] != 0:
            info += 'unsafe goal provided'
    if len(info) != 0:
        print('\nWarning:', info, ' NO path planned')
        return []
    frontier_fwd, path_fwd = [], []
    frontier_bkw, path_bkw = [], []
    m, n = len(grid), len(grid[0])
    heappush(frontier_fwd, [0, start])
    goal.theta -= 180
    heappush(frontier_bkw, [0, goal])
    came_from_fwd, cost_so_far_fwd = {}, {}
    came_from_bkw, cost_so_far_bkw = {}, {}
    came_from_fwd[start] = None
    came_from_bkw[goal] = None
    cost_so_far_fwd[start] = 0
    cost_so_far_bkw[goal] = 0
    while frontier_fwd or frontier_bkw:
        if frontier_fwd:
            _, current_fwd = heappop(frontier_fwd)
        if frontier_bkw:
            _, current_bkw = heappop(frontier_bkw)
        if (current_fwd.x -  current_bkw.x) ** 2 + (current_fwd.y - current_bkw.y) ** 2 <= epsilon:
            while current_fwd != start:
                path_fwd.append(current_fwd)
                current_fwd = came_from_fwd[current_fwd]
            path_fwd.append(start)
            while current_bkw != goal:
                current_bkw.theta -= 180
                path_bkw.append(current_bkw)
                current_bkw = came_from_bkw[current_bkw]
            goal.theta -= 180
            path_bkw.append(goal)
            
            # Remove loops by finding first intersection
            k = i = 0
            while i < min(len(path_fwd), len(path_bkw)):
                if heuristic(path_fwd[i], path_bkw[i]) <= epsilon:
                    k = i
                i += 1
            return path_fwd[k+1:][::-1] + path_bkw[k:]
        
        for next_fwd in current_fwd.get_neighbors():
            if 0 <= next_fwd.x < m and 0 <= next_fwd.y < n and grid[next_fwd.y, next_fwd.x] == 0:
                new_cost = cost_so_far_fwd[current_fwd] + 1 #
                if next_fwd not in cost_so_far_fwd or new_cost < cost_so_far_fwd[next_fwd]:
                    cost_so_far_fwd[next_fwd] = new_cost
                    heuristic_cost = heuristic_fwd(next_fwd, current_bkw)
                    priority = new_cost + heuristic_cost
                    heappush(frontier_fwd, [priority, next_fwd])
                    came_from_fwd[next_fwd] = current_fwd
        for next_bkw in current_bkw.get_neighbors():
            if 0 <= next_bkw.x < m and 0 <= next_bkw.y < n and grid[next_bkw.y, next_bkw.x] == 0:
                new_cost = cost_so_far_bkw[current_bkw] + 1 #
                if next_bkw not in cost_so_far_bkw or new_cost < cost_so_far_bkw[next_bkw]:
                    cost_so_far_bkw[next_bkw] = new_cost
                    heuristic_cost = heuristic_bkw(next_bkw, current_fwd)
                    priority = new_cost + heuristic_cost
                    heappush(frontier_bkw, [priority, next_bkw])
                    came_from_bkw[next_bkw] = current_bkw
    return []

def make_path(msg):
    global inflated_grid, resolution, height, width, origin, transformer, pose_msg, path_list, index, planning_speed, planning_epsilon
    if not pose_msg:
        if rospy.Time.now().secs % 100 == 0:
            print("No pose data received")
        return
    try:
        if msg.header.frame_id != "map":
            msg = transformer.transformPoint("map", msg)
        g_x = int((msg.point.x - origin.x) / resolution)
        g_y = int((msg.point.y - origin.y) / resolution)
        g_o = None
    except AttributeError:
        if msg.header.frame_id != "map":
            msg = transformer.transformPose("map", msg)
        g_x = int((msg.pose.position.x - origin.x) / resolution)
        g_y = int((msg.pose.position.y - origin.y) / resolution)
        g_o = get_yaw(msg.pose.orientation) * 180 / np.pi
    except (ExtrapolationException, LookupException):
        return
    if path_reset:
        path_list, index = [], 1
        global_path.poses = []
    if not path_list:
        curr = pose_msg
    else: 
        curr = global_path.poses.pop()
    s_x = int((curr.pose.position.x - origin.x) / resolution)
    s_y = int((curr.pose.position.y - origin.y) / resolution)
    s_o = get_yaw(curr.pose.orientation) * 180 / np.pi
    start = Node(s_x, s_y, s_o)
    goal = Node(g_x, g_y, g_o)
    if g_o is None:
        path = hybrid_a_star_planner(inflated_grid, start, goal, planning_speed, planning_epsilon)
        
    else:
        if not path_list:
            path = hybrid_a_star_planner(inflated_grid, start, goal, planning_speed, planning_epsilon, backward=True)
        else:
            path = bidirectional_hybrid_a_star_planner(inflated_grid, start, goal, planning_speed, planning_epsilon)
    for pose in path:
        new = PoseStamped()
        new.header.stamp = rospy.Time.now()
        new.header.frame_id = "map"
        new.pose.position.x = pose.x * resolution + origin.x
        new.pose.position.y = pose.y * resolution + origin.y
        yaw = pose.theta * np.pi / 180
        new.pose.orientation = Quaternion(*quaternion_from_euler(0, 0, yaw))
        global_path.poses.append(new)
    
    path_pub.publish(global_path)
    if path_reset: 
        print("... discarding previous path", ' '*35)
    else:
        print("... appending to previous path", ' '*35)
    rospy.sleep(1)
    print(f'published path with length {len(global_path.poses)} on topic /global_path', ' '*12)

def get_updated_global_path(msg):
    global path_list, index, global_path
    path_list = []
    for p in msg.poses:
        x = p.pose.position.x
        y = p.pose.position.y
        yaw = get_yaw(p.pose.orientation)
        path_list.append(np.array([x, y, yaw]))
        
def reset_path_planner():
    global path_reset
    while not rospy.is_shutdown():
        response = get_pressed_key(0.01)
        if response == 't':
            path_reset = not path_reset
#         print(f"{' '*50}[mode: {'reset]  ' if path_reset else 'append] '}", end="\r") 
        rospy.sleep(0.005)
    print('\n... execution stopped')
    
if __name__ == "__main__":
    rospy.init_node("global_path_planner")
    transformer = TransformListener()
    transformer.waitForTransform("map", "odom", rospy.Time(0), rospy.Duration(5))
    path_pub = rospy.Publisher("/global_path", Path, queue_size=10, latch=True)
    planner_pose_pub = rospy.Publisher("/planner_pose", PoseStamped, queue_size=10)
    cost_map_pub = rospy.Publisher("/global_costmap", OccupancyGrid, queue_size=10, latch=True)
    ref_pose_pub = rospy.Publisher('/reference_pose', PoseStamped, queue_size=10)
    rospy.Subscriber("clicked_point", PointStamped, make_path)
    rospy.Subscriber("move_base_simple/goal", PoseStamped, make_path)
    try:
        if 'amcl' in argv[1]:
            rospy.Subscriber("amcl_pose", PoseWithCovarianceStamped, update_pose)
        else:
            rospy.Subscriber(argv[1], PoseStamped, update_pose)
        print(f'receiving pose from subscribed topic: {argv[1]}')
    except IndexError:
        print(f'provide a pose topic as command line arguments\n  USAGE: python3 {argv[0]} </pose_topic_name>')
        exit()
    rospy.Subscriber("global_path", Path, get_updated_global_path)
    saved_map = rospy.wait_for_message("map", OccupancyGrid, timeout=5)
    print("received data from topic /map ... generating cost map ...")
    height, width = saved_map.info.height, saved_map.info.width
    resolution = saved_map.info.resolution 
    origin = saved_map.info.origin.position
    grid = np.array(saved_map.data).reshape([height, width])
    kernel, iters = np.ones((3, 3)), 5
    grid = (100 * (grid != 0) * 100).astype(np.uint8)
    inflated_grid = cv.dilate(grid, kernel, iterations=iters) 
    cost_map = OccupancyGrid()
    cost_map.header = saved_map.header
    cost_map.info = saved_map.info
    cost_map.data = inflated_grid.ravel().astype(np.int8)
    cost_map_pub.publish(cost_map)
    print("publishing cost map on topic /global_costmap")
    try:
        default_mode = (argv[2] != '-p' and argv[2] == '-y')
        rospy.sleep(1)
    except IndexError:
        default_mode = input('continue in default mode ? [y/N] : ') != 'N'
    if not default_mode:
        print('entered platoon mode')
        try:
            print('... waiting for intial goal from /platoon/leader/pose  ', end='\r')
            goal_msg = rospy.wait_for_message('/platoon/leader/pose', PoseStamped, timeout=5)
            print('... waiting for reference gap from /platoon/ref_gap   ', end='\r')
            ref_gap = rospy.wait_for_message('/platoon/ref_gap', Float64, timeout=5 ).data
            goal_msg = transformer.transformPose("map", goal_msg)
            x = goal_msg.pose.position.x
            y = goal_msg.pose.position.y
            o = get_yaw(goal_msg.pose.orientation)
            x -= ref_gap * np.cos(o)
            y -= ref_gap * np.sin(o)
            goal_msg.pose.position.x = x
            goal_msg.pose.position.y = y
            make_path(goal_msg)

        except Exception as e:
            print(e, '... data not received from subscribed topics')
            
    print("\n  enter 't' to toggle path modes reset/append\n  click on map to publish goal ...")
    listen_reset = Thread(target=reset_path_planner)
    listen_reset.start()
    listen_reset.join()
    rospy.spin()
     
 
  
# def transform_pose_message(msg, to_frame_id):
#     global transformer
#     trs, rot = transformer.lookupTransform(to_frame_id, msg.header.frame_id, rospy.Time(0))
#     new_msg = PoseStamped()
#     new_msg.header = msg.header
#     new_msg.header.frame_id = to_frame_id
#     o = msg.pose.orientation
#     rpy = euler_from_quaternion([o.x, o.y, o.z, o.w])
#     new_rpy = np.array(euler_from_quaternion(rot)) + rpy
#     quat = quaternion_from_euler(*new_rpy)
#     new_msg.pose.orientation = Quaternion(*quat)
#     x = msg.pose.position.x
#     y = msg.pose.position.y
#     theta = new_rpy[-1]
#     new_msg.pose.position.x = x * np.cos(theta) + y * -np.sin(theta) + trs[0]
#     new_msg.pose.position.y = x * np.sin(theta) + y * np.cos(theta) + trs[1]
#     return new_msg