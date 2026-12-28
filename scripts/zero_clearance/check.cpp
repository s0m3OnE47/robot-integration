// Check bimanual example poses in memory. No ROS node, controller, or hardware.
#include <geometric_shapes/shapes.h>
#include <moveit/planning_scene/planning_scene.hpp>
#include <srdfdom/model.h>
#include <urdf/model.hpp>

#include <iostream>
#include <memory>
#include <set>
#include <string>

int main(int argc, char** argv) {
  const bool paired = argc == 4 && std::string(argv[3]) == "--paired";
  if (!paired && argc != 3) return 2;
  auto urdf = std::make_shared<urdf::Model>();
  auto srdf = std::make_shared<srdf::Model>();
  if (!urdf->initFile(argv[1]) || !srdf->initFile(*urdf, argv[2])) return 2;
  auto model = std::make_shared<moveit::core::RobotModel>(urdf, srdf);
  planning_scene::PlanningScene scene(model);
  int links, shapes, boxes, samples;
  if (!(std::cin >> links >> shapes >> boxes >> samples) || boxes < 1 || samples < 1) return 2;
  for (const auto* link : model->getLinkModelsWithCollisionGeometry()) {
    --links;
    shapes -= static_cast<int>(link->getShapes().size());
  }
  if (links != 0 || shapes != 0) {
    std::cerr << "Incomplete collision geometry. Check the installed description.\n";
    return 2;
  }
  for (int i = 0; i < boxes; ++i) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    double x, y, z, dx, dy, dz;
    if (!(std::cin >> x >> y >> z >> dx >> dy >> dz) || dx <= 0 || dy <= 0 || dz <= 0) return 2;
    pose.translation() = Eigen::Vector3d(x, y, z);
    scene.getWorldNonConst()->addToObject("fixture_" + std::to_string(i),
                                          std::make_shared<shapes::Box>(dx, dy, dz), pose);
  }
  moveit::core::RobotState state(model);
  state.setToDefaultValues();
  collision_detection::CollisionRequest request;
  request.contacts = true;
  request.max_contacts = 10;
  int failures = 0;
  std::set<std::string> reported;
  for (int i = 0; i < samples; ++i) {
    std::string name, arm;
    double grip;
    if (paired) {
      // Both arms, their independently measured openings, and the bend already
      // expressed in URDF coordinates. Encoder limits are checked separately.
      arm = "both";
      if (!(std::cin >> name)) return 2;
    } else if (!(std::cin >> arm >> name >> grip) || (arm != "left" && arm != "right")) {
      return 2;
    }
    for (const std::string side : {"left", "right"}) {
      if (paired && !(std::cin >> grip)) return 2;
      if (!paired && !state.setToDefaultValues(side + "_arm", "hanging")) return 2;
      state.setVariablePosition("openarm_" + side + "_finger_joint1", grip);
      if (!paired && side != arm) continue;
      for (int j = 1; j <= 7; ++j) {
        double angle;
        if (!(std::cin >> angle)) return 2;
        state.setVariablePosition("openarm_" + side + "_joint" + std::to_string(j), angle);
      }
    }
    state.update();
    collision_detection::CollisionResult result;
    scene.checkCollision(request, result, state);
    if (result.collision || !state.satisfiesBounds()) {
      ++failures;
      if (!reported.insert(arm + name).second) continue;
      std::cerr << arm << " to " << name;
      if (!paired) std::cerr << ", finger travel " << 1000*grip << " mm";
      if (!state.satisfiesBounds()) std::cerr << " outside URDF limits";
      for (const auto& [pair, contacts] : result.contacts)
        std::cerr << " [" << pair.first << " / " << pair.second << "]";
      std::cerr << '\n';
    }
  }
  std::cout << samples << " model poses checked, " << failures << " failures.\n";
  return failures == 0 ? 0 : 1;
}
