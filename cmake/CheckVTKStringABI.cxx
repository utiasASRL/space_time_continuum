// Links only if this build uses the libstdc++ string ABI VTK was built with (see CheckVTKStringABI.cmake).
#include <string>

#include <vtkNew.h>
#include <vtkObject.h>

int main()
{
    vtkNew<vtkObject> object;
    // Qualified, so the calls are not virtual and must link to VTK's own symbols, whose mangled
    // names carry the std::string ABI.
    object->vtkObject::SetObjectName(std::string("abi"));
    return object->vtkObject::GetObjectName() == "abi" ? 0 : 1;
}
