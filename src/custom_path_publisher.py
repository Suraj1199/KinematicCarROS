#!/usr/bin/env python3

from sys import argv, exit
import rospy
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, PointStamped

path = Path()
path.header.frame_id = "odom"

def add_to_path(pose):
    global path
    path.poses.append(pose)
    pub.publish(path)
    rospy.loginfo('%s\n', path)

def make_path(point):
    if not path.poses:
        init_pose = rospy.wait_for_message(argv[1], PoseStamped, timeout=10)
        add_to_path(init_pose)

    path.header.stamp = rospy.Time.now()
    pose = PoseStamped()
    pose.header.frame_id = "odom"
    pose.pose.position.x = point.point.x
    pose.pose.position.y = point.point.y
    add_to_path(pose)

if __name__ == '__main__':
    try:
        rospy.init_node('path_publisher')
        print('subscribed to topic:', argv[1], '\nstarted publishing on topic: /path')
        pub = rospy.Publisher('/path', Path, queue_size=10, latch=True)
        rospy.Subscriber('/clicked_point', PointStamped, make_path)
        rospy.spin()
    except IndexError:
        print('provide a topic publishing geometry_msgs.PoseStamped as command line argument\n  USAGE: python3 waypoint_following.py </topic_name>')
        exit()

