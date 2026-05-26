#ifndef RUN_TIME
#define RUN_TIME

#include <string>
#include <sstream>
#include <ctime>
#include <iomanip>

inline const std::string& getRunTimeStamp() {
	static const std::string timestamp = []() { 
		std::time_t t = std::time(nullptr);
		std::tm* tm = std::localtime(&t);
		std::ostringstream oss;
		oss << std::put_time(tm, "%Y%m%d_%H%M");
		return oss.str();
	    }();
	return timestamp;
}

#endif
