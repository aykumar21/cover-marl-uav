# Layer B dev setup: Windows 10 + WSL2 + Ubuntu 22.04 + ROS 2 Humble + Gazebo Classic + PX4 SITL

Windows 10 has no WSLg, so Gazebo runs **headless** (no 3D window) and QGroundControl runs on Windows.
Work only inside the Linux home folder (`~`), never under `/mnt/c/...` (slow, and breaks line endings and symlinks).

## 1. WSL2 + Ubuntu 22.04 (Windows PowerShell as Administrator)
```powershell
winver                                   # need Windows 10 version 2004+ (build 19041+)
wsl --install -d Ubuntu-22.04            # reboot when asked, then create a Linux user
wsl -l -v                                # Ubuntu-22.04 must show VERSION 2
```
Optional `C:\Users\User\.wslconfig` (then `wsl --shutdown`):
```ini
[wsl2]
memory=10GB      # leave a few GB for Windows
processors=6
swap=8GB
```
Check: in Ubuntu, `lsb_release -a` shows 22.04.

## 2. ROS 2 Humble (ros-base, no GUI)
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y locales software-properties-common curl
sudo locale-gen en_US en_US.UTF-8 && sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
sudo add-apt-repository -y universe
export ROS_APT_SOURCE_VERSION=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F "tag_name" | awk -F\" '{print $4}')
curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.$(. /etc/os-release && echo $UBUNTU_CODENAME)_all.deb"
sudo dpkg -i /tmp/ros2-apt-source.deb
sudo apt update
sudo apt install -y ros-humble-ros-base ros-dev-tools
echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc && source ~/.bashrc
```
Check: `ros2 doctor` (warnings are fine); `ros2 run demo_nodes_cpp talker` may need `ros-humble-demo-nodes-cpp`.

## 3. Gazebo Classic 11 (with its ROS 2 plugins)
```bash
sudo apt install -y ros-humble-gazebo-ros-pkgs gazebo libgazebo-dev
```
Check: `gzserver --version` prints 11.x.

## 4. PX4 (SITL only)
```bash
cd ~
git clone https://github.com/PX4/PX4-Autopilot.git --recursive
cd PX4-Autopilot
bash ./Tools/setup/ubuntu.sh --no-nuttx --no-sim-tools
```
- `--no-sim-tools`: do not install the new Gazebo (Harmonic), which would conflict with Classic.
- `--no-nuttx`: skip the flight-controller toolchain; SITL doesn't need it.
Then close the terminal and reopen it (or `wsl --shutdown` from Windows).

## 5. First flight (headless)
```bash
cd ~/PX4-Autopilot
HEADLESS=1 make px4_sitl gazebo-classic
```
The first build takes a while. Success: the `pxh>` prompt and `[ecl/EKF] commencing GPS fusion`. Then:
```
pxh> commander takeoff
pxh> commander land
```

## 6. QGroundControl on Windows
WSL2 sits behind a virtual network, so PX4 must send MAVLink to the Windows host:
```bash
# in a second Ubuntu terminal
ip route | grep default | awk '{print $3}'     # Windows host IP, e.g. 172.2x.x.1
```
```
pxh> mavlink start -t <that IP>
```
Start QGroundControl on Windows; it should connect on UDP 14550. If not: allow QGroundControl through Windows Firewall (private and public networks).

## 7. Later: ROS 2 bridge (uXRCE-DDS), needed for px4_bridge/
```bash
cd ~ && git clone -b v2.4.3 https://github.com/eProsima/Micro-XRCE-DDS-Agent.git
cd Micro-XRCE-DDS-Agent && mkdir build && cd build && cmake .. && make && sudo make install && sudo ldconfig /usr/local/lib/
MicroXRCEAgent udp4 -p 8888      # while PX4 SITL runs; then `ros2 topic list` shows /fmu/out/...
```
ROS 2 also needs `px4_msgs` built in a colcon workspace (next step after this guide).

## Notes
- Gazebo Classic reached end of life upstream; PX4 still supports it on Ubuntu 22.04 only. Fine for the smoke test and transfer checks; final Layer B runs may move to Gazebo Harmonic on native Ubuntu.
- Our 2D simulator and tests run on Windows Python or in WSL; PX4 work stays in WSL.
