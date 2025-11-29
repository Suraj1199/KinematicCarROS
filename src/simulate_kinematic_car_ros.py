import rospy
import numpy as np
from geometry_msgs.msg import PoseStamped, Quaternion
from tf.transformations import quaternion_from_euler
from std_msgs.msg import Float64
from select import select
import sys
if sys.platform == 'win32':
    import msvcrt
else:
    import tty
    import termios

def get_pressed_key(timeout):
    if sys.platform == 'win32':
        key = msvcrt.getwch()
    else:
        settings = termios.tcgetattr(sys.stdin)
        tty.setraw(sys.stdin.fileno())
        rlist, _, _ = select([sys.stdin], [], [], timeout)
        if rlist: 
            key = sys.stdin.read(1)
        else: key = ''
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    return key

''''''''''''''''''''''''''''''
sampling_time = 0.05
velocity_increment = 0.25
velocity_limit = (-1, 2.5)
steering_increment = np.pi / 36 
steering_limit = (-np.pi / 3, np.pi / 3)
''''''''''''''''''''''''''''''
x, y, yaw = 0, 0, 0
Lf, Lr, key = 0.1, 0.1, ''
velocity, steering = 0, 0
pose_msg = PoseStamped()
pose_msg.header.frame_id = "map"
''''''''''''''''''''''''''''''

def update_velocity(msg):
    global velocity
    velocity = np.clip(msg.data, *velocity_limit)

def update_steering(msg):
    global steering
    steering = np.clip(msg.data, *steering_limit)
    
if __name__ == "__main__":
    print('started node kinematic_car_model ...')
    rospy.init_node("kinematic_car_model")
    pose_pub = rospy.Publisher("fake_car_pose", PoseStamped, queue_size=10)
    vel_pub = rospy.Publisher("fake_car/vel", Float64, queue_size=10)
    rospy.sleep(0.01)
    try:
        velocity_topic = sys.argv[1]
        rospy.Subscriber(velocity_topic, Float64, update_velocity)
    except: velocity_topic = ''
    try:
        steering_topic = sys.argv[2]
        rospy.Subscriber(steering_topic, Float64, update_steering)
    except: steering_topic = ''
    print(f"\tsubscribed to velocity topic : {velocity_topic}\n\tsubscribed to steering topic : {steering_topic}\nenter a key to perform the corresponding function:\n\t'w' - increase velocity by {velocity_increment} m/s\n\t's' - decrease velocity by {velocity_increment} m/s\n\t'a' - increase steering by {steering_increment:.3f} rad\n\t'd' - decrease steering by {steering_increment:.3f} rad\n\t'r' - reset position (x, y) and yaw\n\t't' - toggle between modes auto/manual\n\t'q' - stop execution and quit")
    print("enter 'space' in manual mode to simulate one timestep\n") 
    auto_mode = False
    while key != 'q':
        key = get_pressed_key(sampling_time)
        if key == 't':
            auto_mode = not auto_mode
        if key == 'r':
            x, y, yaw = 0, 0, 0
        elif key in list('wasd'):
            if key == 'w':
                velocity += velocity_increment
            elif key == 's':
                velocity -= velocity_increment
            elif key == 'a':
                steering += steering_increment
            elif key == 'd':
                steering -= steering_increment
            velocity = np.clip(velocity, *velocity_limit)
            steering = np.clip(steering, *steering_limit)
        elif key == ' ' or auto_mode:
            if auto_mode and rospy.Time.now().nsecs % 10 == 0:
                continue
            slip = np.arctan(Lr * np.tan(steering) / (Lf + Lr))
            x = x + velocity * np.cos(yaw + slip) * sampling_time
            y = y + velocity * np.sin(yaw + slip) * sampling_time
            yaw = yaw + velocity * np.tan(steering) * np.cos(slip) / (Lf + Lr) * sampling_time
            
        print(f'  velocity : {velocity:>6.2f} m/s | steering : {steering:>8.3f} deg | mode : {"automatic " if auto_mode else "manual    "}', end='\r')
        
        pose_msg.header.seq += 1
        pose_msg.header.stamp = rospy.Time.now()
        pose_msg.pose.position.x = x
        pose_msg.pose.position.y = y
        pose_msg.pose.orientation = Quaternion(*quaternion_from_euler(0, 0, yaw))
        pose_pub.publish(pose_msg)
        vel_pub.publish(Float64(velocity))
#         rospy.sleep(sampling_time)
        
    print('\n... execution stopped')