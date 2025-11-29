#!/usr/bin/env python3

print('Instatiating car object ... ', end='')
import numpy as np
from sys import argv, exit
import rospy
from time import time
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped, PointStamped
from tf.transformations import euler_from_quaternion
from jetracer.nvidia_racecar import NvidiaRacecar
car = NvidiaRacecar()
car.throttle_gain = 0.4
print('DONE')

# CONTROL GAINS
Kp_st = 0
Kd_st = 0
Ki_st = 0
K_vel = 0

# GLOBAL VARIABLES
path = [PoseStamped()]
prev_err, resd_err, i = 0, 0, 1
ref_point = PointStamped()

def controller(msg):
    global Kp_st, Ki_st, Kd_st, K_vel, prev_err, resd_err, path, i

    d = msg.pose.position
    o = msg.pose.orientation
    yaw = euler_from_quaternion([o.x, o.y, o.z, o.w])[-1] # offset = pi / 2 radians
    cur_xy = np.array([d.x, d.y])

    fut_xy = cur_xy + look * np.array([np.cos(yaw), np.sin(yaw)])
    fut_pose = msg
    fut_pose.pose.position.x = fut_xy[0]
    fut_pose.pose.position.y = fut_xy[1]
    fut_pose_pub.publish(fut_pose)

    try:        
        p1, p2 = path[i - 1: i + 1]
        sign = 1 if (p2[0] - p1[0]) * (fut_xy[1] - p1[1]) > (p2[1] - p1[1]) * (fut_xy[0] - p1[0]) else -1
        l2 = np.sum((p1 - p2) ** 2)
        scale = np.sum((fut_xy - p1) * (p2 - p1)) / l2
        if scale > 1: i += 1 
        
        ref_xy = p1 + max(0, min(1, scale)) * (p2 - p1)
        ref_point.header = msg.header
        ref_point.point.x = ref_xy[0]
        ref_point.point.y = ref_xy[1]
        ref_point_pub.publish(ref_point)
        
        err = np.square(ref_xy - fut_xy).sum() * sign
        car.steering = Kp_st * err + Kd_st * (prev_err - err) / dt + Ki_st * resd_err * dt
        car.throttle = throttle
        prev_err = err
        resd_err += err
        
        print(f'error: {err:.4f}\t|\tsteer: {car.steering:.4f}\t|\tthrottle: {car.throttle:.4f}')
        
    except ValueError:
        rospy.loginfo(' reached end of path ...')
        car.throttle = 0
        car.steering = 0
        
def make_path(msg):
    global path
    for pose in msg.poses:
        p = pose.pose.position 
        path.append([p.x, p.y])
    path = np.array(path)

def add_to_path(point):
    global path
    path = np.vstack([path, [point.point.x, point.point.y]])
    
if __name__ == '__main__':
    try:
        rospy.init_node('waypoint_follower')
        rospy.Subscriber(argv[1], PoseStamped, controller)
        rospy.Subscriber('/clicked_point', PointStamped, add_to_path)
        fut_pose_pub = rospy.Publisher('/future_pose', PoseStamped, queue_size=10)
        ref_point_pub = rospy.Publisher('/reference_point', PointStamped, queue_size=10)
        if len(argv) == 2:
            make_path(rospy.wait_for_message(argv[2], Path, timeout=10))
            print("subscribed to topic: " + argv[2])
        print('subscriped to topics\n\t' + argv[1] + '\n\t/clicked_point\nstarted publishing on topics\n\t/future_pose\n\t/reference_point')
        rospy.spin()

    except IndexError:
        print('provide a topic publishing geometry_msgs.PoseStamped as command line argument\n  USAGE: python3 waypoint_following.py </pose_topic_name> [/path_topic_name]')
        exit()

    except rospy.exceptions.ROSException as e:
        print(e, '\n ERROR: path topic was mentioned but no path was published ... exiting')
        exit()
    finally:
        car.throttle = 0
        car.steering = 0

