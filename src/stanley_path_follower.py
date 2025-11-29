#!/usr/bin/env python3

import rospy
import numpy as np
from sys import argv
from std_msgs.msg import Float64 
from tf import TransformListener
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from tf.transformations import euler_from_quaternion
get_yaw = lambda o: euler_from_quaternion([o.x, o.y, o.z, o.w])[-1]
euclidean = lambda p, q: np.sqrt((np.subtract(p, q) ** 2).sum())

''''''''''''''''''''''''
gain_K = 2
steering = 0
velocity = None
current_pose = None
''''''''''''''''''''''''
    
def update_pose(msg):
    global current_pose, transformer
    try: 
        msg.pose.covariance
        p = PoseStamped()
        p.header = msg.header
        p.pose = msg.pose.pose
        msg = p
    except: pass
    if msg.header.frame_id != "map":
        try: current_pose = transformer.transformPose("map", msg)
        except: return
    current_pose = msg

def update_velocity(msg):
    global velocity
    velocity = msg.data + 1e-7

def calculate_errors(current, reference, on_prediction=True, dt=0.05, L=0.25):
    global velocity, steering
    c_x = current.pose.position.x
    c_y = current.pose.position.y
    c_yaw = get_yaw(current.pose.orientation)
    if on_prediction:
        c_x = c_x + velocity * np.cos(c_yaw) * dt
        c_x = c_x + velocity * np.sin(c_yaw) * dt
        c_yaw = c_yaw + velocity * np.tan(steering) * dt / L
    r_x = reference.pose.position.x
    r_y = reference.pose.position.y
    r_yaw = get_yaw(reference.pose.orientation)
    
    cross_track_error = euclidean([r_x, r_y], [c_x, c_y]) 
    dist = cross_track_error
    e_x = c_x - r_x + dist * np.cos(r_yaw + np.pi / 2)
    e_y = c_y - r_y + dist * np.sin(r_yaw + np.pi / 2)
    right = e_x ** 2 + e_y ** 2
    e_x = c_x - r_x + dist * np.cos(r_yaw - np.pi / 2)
    e_y = c_y - r_y + dist * np.sin(r_yaw - np.pi / 2)
    left = e_x ** 2 + e_y ** 2
    if right < left: direction = 1
    else: direction = -1
    cross_track_error *= direction
    heading_error = (r_yaw - c_yaw)
    return heading_error, cross_track_error
    
def stanley_controller(msg):
    global current_pose, transformer, velocity, steering, gain_K
    if current_pose is None or velocity is None:
        print("... waiting for published data on subscribed topics", end="\r")
        return
    heading_error, cross_track_error = calculate_errors(current_pose, msg)
    steering = heading_error + np.arctan(gain_K * cross_track_error / velocity)
    print(f' heading_error : {heading_error:>7.3f} | cross_track_error : {cross_track_error:>7.3f}   ', end="\r")
    steer_pub.publish(Float64(steering))    
    
    
if __name__ == '__main__':
    try:
        print('started node stanley_path_follower ...')
        rospy.init_node('stanley_path_follower')
        transformer = TransformListener()
        transformer.waitForTransform("map", "odom", rospy.Time(0), rospy.Duration(10))
        steer_pub = rospy.Publisher("stanley/steering", Float64, queue_size=10)
        if 'amcl' in argv[1]:
            rospy.Subscriber(argv[1], PoseWithCovarianceStamped, update_pose)
        else:
            rospy.Subscriber(argv[1], PoseStamped, update_pose)
        rospy.Subscriber(argv[2], Float64, update_velocity)
        rospy.Subscriber('reference_pose', PoseStamped, stanley_controller)
        print(f"subscribed to pose topics:\n\t{argv[1]}\n\t/reference_pose\nsubscribed to velocity topic: {argv[2]}")
        rospy.spin()

    except IndexError:
        print(f'provide pose and velocity topics as command line arguments\n  USAGE: python3 {argv[0]} </pose_topic_name> </velocity_topic_name>')

    except rospy.exceptions.ROSException as e:
        print('\n', e)
    finally:
        print('\n... exiting')
        

